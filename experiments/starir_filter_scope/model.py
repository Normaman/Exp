"""Expand filtering, not encoder/skip/RGB branches; preserve official key names.

six: existing six-block dynamic model exactly.
decoder: all 17 decoder/refinement StarModules, original DFFNs.
joint_shared/joint: both filters in those 17 blocks, a shared per-block context
and two response heads. Shared ignores image descriptors (capacity control).
"""
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

from experiments.starir_conditional_filter.model import (
    StarIR as SixBlockStarIR, ConditionalStarModule, AUDIT_MODES,
)

ARMS = ("baseline", "six", "decoder", "joint_shared", "joint")
DEFAULT_ARMS = ("six", "decoder", "joint_shared", "joint")


def patches(x):
    return rearrange(x, "b c (h p) (w q) -> b c h w p q", p=8, q=8)


def response_map(response, b, nh, nw, channels, groups, audit):
    response = response.reshape(b, nh * nw, groups, 8, 5)
    if audit == "uniform":
        response = response.mean(1, keepdim=True).expand_as(response)
    elif audit == "shuffle":
        response = response.roll(1, dims=1)
    elif audit not in ("native", "bypass"):
        raise ValueError(audit)
    return rearrange(response, "b (h w) g p q -> b g h w p q", h=nh, w=nw).repeat_interleave(channels // groups, 1)


def record_response(module, spectrum, base, delta):
    if module.collect_diagnostics:
        with torch.no_grad():
            reference = spectrum.detach() * base.detach()
            module.last_diagnostics = dict(
                response_rms=delta.detach().square().mean().sqrt(),
                local_response_std=delta.detach().std((2, 3), unbiased=False).mean(),
                relative_spectral_update=(spectrum.detach() * delta.detach()).abs().square().mean().sqrt()
                    / reference.abs().square().mean().sqrt().clamp_min(1e-8),
            )


class DualHeadStarModule(ConditionalStarModule):
    """Return the DFFN response explicitly: no mutable forward context cache.

Both heads use the same local q/v/spectrum descriptor and learned trunk.
The DFFN head does not look at future DFFN features or perform another FFT.
"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        previous = self.conditioner.body[-1]
        head = nn.Conv2d(previous.in_channels, 2 * previous.out_channels, 1)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        self.conditioner.body[-1] = head

    def forward(self, x):
        q, v = self.to_hidden_dw(self.to_hidden(x)).chunk(2, 1)
        qp, vp = patches(q), patches(v)
        b, c, nh, nw, _, _ = qp.shape
        g = self.conditioner.groups
        with torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.rfft2(qp.float())
            if self.audit_mode == "bypass":
                first = second = spectrum.real.new_zeros(b * nh * nw, g, 8, 5)
            else:
                first, second = self.conditioner(qp, vp, spectrum, self.mode).chunk(2, 1)
            delta = response_map(first, b, nh, nw, c, g, self.audit_mode)
            dffn_delta = response_map(second, b, nh, nw, c, g, self.audit_mode)
            out = torch.fft.irfft2(spectrum * (self.fft_FSAS + delta), s=(8, 8))
            record_response(self, spectrum, self.fft_FSAS, delta)
        out = rearrange(out, "b c h w p q -> b c (h p) (w q)")
        out = self.norm(out)
        out = self.spatial(v) * out
        out = self.plain_channel(out) * out
        return self.project_out(out), dffn_delta


class ConditionalDFFN(nn.Module):
    """Reuse the original DFFN parameters and FFT pair, with an external head."""

    def __init__(self, original):
        super().__init__()
        self.project_in, self.dwconv = original.project_in, original.dwconv
        self.project_out, self.fft = original.project_out, original.fft
        self.dim, self.patch_size = original.dim, original.patch_size
        self.collect_diagnostics, self.last_diagnostics = False, {}

    def forward(self, x, delta):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, 1)
        x = self.project_out(F.gelu(x1) * x2)
        with torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.rfft2(patches(x).float())
            out = torch.fft.irfft2(spectrum * (self.fft + delta), s=(8, 8))
            record_response(self, spectrum, self.fft, delta)
        return rearrange(out, "b c h w p q -> b c (h p) (w q)")


class JointStarBlock(nn.Module):
    def __init__(self, original, mode, groups, hidden, response_limit):
        super().__init__()
        self.norm1, self.norm2 = original.norm1, original.norm2
        self.attn = DualHeadStarModule(original.attn.dim, original.attn.project_out.bias is not None,
                                      mode, groups, hidden, response_limit)
        migrate(self.attn, original.attn)
        self.ffn = ConditionalDFFN(original.ffn)

    def forward(self, x):
        update, delta = self.attn(self.norm1(x))
        x = x + update
        return x + self.ffn(self.norm2(x), delta)


def migrate(replacement, original):
    result = replacement.load_state_dict(original.state_dict(), strict=False)
    if result.unexpected_keys or any(not key.startswith("conditioner.") for key in result.missing_keys):
        raise RuntimeError("Unexpected original StarModule migration mismatch")


class StarIR(SixBlockStarIR):
    def __init__(self, arm="joint", groups=8, hidden=24, response_limit=.5, **kwargs):
        if arm not in ARMS:
            raise ValueError(arm)
        # Keep the six-block implementation unchanged and exactly reproducible.
        super().__init__("dynamic" if arm == "six" else "baseline", groups=groups,
                         hidden=hidden, response_limit=response_limit, **kwargs)
        self.filter_arm = arm
        if arm in ("baseline", "six"):
            return
        with torch.random.fork_rng(devices=[]):
            for stage in (self.decoder_level3, self.decoder_level2, self.decoder_level1, self.refinement):
                for i, block in enumerate(stage):
                    if arm == "decoder":
                        replacement = ConditionalStarModule(block.attn.dim, block.attn.project_out.bias is not None,
                                                            "dynamic", groups, hidden, response_limit)
                        migrate(replacement, block.attn)
                        block.attn = replacement
                    else:
                        stage[i] = JointStarBlock(block, "shared" if arm == "joint_shared" else "dynamic",
                                                  groups, hidden, response_limit)

    def conditional_modules(self):
        return [m for m in self.modules() if isinstance(m, (ConditionalStarModule, ConditionalDFFN))]

    def set_audit_mode(self, mode):
        if mode not in AUDIT_MODES or (self.filter_arm == "baseline" and mode != "native"):
            raise ValueError(mode)
        for m in self.modules():
            if isinstance(m, ConditionalStarModule):
                m.audit_mode = mode

    def coverage(self):
        return dict(star_filters=sum(isinstance(m, ConditionalStarModule) for m in self.modules()),
                    dffn_filters=sum(isinstance(m, ConditionalDFFN) for m in self.modules()),
                    encoder_changed=False, skips_changed=False, all_weights_trainable=True)
