"""Replace six StarModule filters, not StarBlocks, skips, or RGB outputs."""

import math
import torch
from torch import nn
from einops import rearrange

from third_party.starir_reference.official_all_in_one_model import StarModule
from experiments.starir_local_frequency.model import StarIR as PaddedOfficialStarIR


ARMS = ("baseline", "shared", "dynamic")
AUDIT_MODES = ("native", "bypass", "uniform", "shuffle")


class ResponsePredictor(nn.Module):
    """Shared and dynamic controls have exactly the same trainable capacity.

    Shared uses a learned frequency template plus coordinates; dynamic also
    receives local feature/spectrum descriptors. Neither receives task labels.
    """

    def __init__(self, groups=8, hidden=24, limit=.5, window=8):
        super().__init__()
        if groups < 1 or hidden < 1 or not math.isfinite(limit) or limit <= 0:
            raise ValueError("Positive groups/hidden and finite positive response limit required")
        self.groups, self.limit, self.window = groups, limit, window
        channels = groups * 5 + 2
        self.template = nn.Parameter(torch.zeros(1, channels, window, window // 2 + 1))
        self.body = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),
            nn.Conv2d(hidden, groups, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)
        # Actual FFT frequency coordinates: full vertical, one-sided horizontal.
        fy, fx = torch.meshgrid(torch.fft.fftfreq(window), torch.fft.rfftfreq(window), indexing="ij")
        self.register_buffer("coordinates", torch.stack((fy, fx))[None], persistent=False)

    def forward(self, q_patch, v_patch, spectrum, mode):
        b, c, nh, nw, h, w = q_patch.shape
        g = self.groups
        if c % g:
            raise ValueError("Channel count must be divisible by filter groups")
        count = b * nh * nw
        with torch.autocast(device_type=spectrum.device.type, enabled=False):
            if mode == "dynamic":
                # Spatial moments retain local context; not a clean-structure proxy.
                moments = []
                for patch in (q_patch, v_patch):
                    grouped = patch.float().reshape(b, g, c // g, nh, nw, h, w)
                    moments.extend((grouped.mean((2, 5, 6)),
                                    (grouped.var((2, 5, 6), unbiased=False) + 1e-6).sqrt()))
                context = torch.cat(moments, 1)
                context = context / (context.square().mean(1, keepdim=True) + 1e-6).sqrt()
                context = rearrange(context, "b c h w -> (b h w) c 1 1").expand(-1, -1, h, w // 2 + 1)
                energy = torch.log1p(spectrum.abs()).reshape(b, g, c // g, nh, nw, h, w // 2 + 1).mean(2)
                energy = rearrange(energy, "b g h w p q -> (b h w) g p q")
                energy = energy - energy.mean((-2, -1), keepdim=True)
                energy = energy / (energy.square().mean((-2, -1), keepdim=True) + 1e-6).sqrt()
                descriptors = torch.cat((context, energy), 1)
            elif mode == "shared":
                descriptors = spectrum.real.new_zeros(count, 5 * g, h, w // 2 + 1)
            else:
                raise ValueError(mode)
            inputs = torch.cat((descriptors, self.coordinates.expand(count, -1, -1, -1)), 1)
            return self.limit * torch.tanh(self.body(inputs + self.template))


class ConditionalStarModule(StarModule):
    def __init__(self, dim, bias=False, mode="dynamic", groups=8, hidden=24, response_limit=.5):
        if mode not in ("shared", "dynamic") or groups < 1 or dim % groups:
            raise ValueError("Valid mode and groups dividing channels required")
        super().__init__(dim, bias)
        self.mode = mode
        self.audit_mode = "native"
        self.collect_diagnostics = False
        self.last_diagnostics = {}
        self.conditioner = ResponsePredictor(groups, hidden, response_limit, self.patch_size)

    def forward(self, x):
        q, v = self.to_hidden_dw(self.to_hidden(x)).split([self.dim, self.dim], dim=1)
        q_patch = rearrange(q, "b c (h p) (w s) -> b c h w p s", p=self.patch_size, s=self.patch_size)
        v_patch = rearrange(v, "b c (h p) (w s) -> b c h w p s", p=self.patch_size, s=self.patch_size)
        b, c, nh, nw, _, _ = q_patch.shape
        with torch.autocast(device_type=q.device.type, enabled=False):
            # Reuse exactly the original single FFT/IFFT pair in this StarModule.
            spectrum = torch.fft.rfft2(q_patch.float())
            if self.audit_mode == "bypass":
                delta = torch.zeros(b, self.conditioner.groups, nh, nw, self.patch_size,
                                    self.patch_size // 2 + 1, device=q.device)
            else:
                response = self.conditioner(q_patch, v_patch, spectrum, self.mode)
                response = response.reshape(b, nh * nw, self.conditioner.groups,
                                            self.patch_size, self.patch_size // 2 + 1)
                if self.audit_mode == "uniform":
                    response = response.mean(1, keepdim=True).expand_as(response)
                elif self.audit_mode == "shuffle":
                    response = response.roll(1, dims=1)
                elif self.audit_mode != "native":
                    raise ValueError(self.audit_mode)
                delta = rearrange(response, "b (h w) g p q -> b g h w p q", h=nh, w=nw)
            delta = delta.repeat_interleave(c // self.conditioner.groups, dim=1)
            filtered = spectrum * (self.fft_FSAS + delta)
            out = torch.fft.irfft2(filtered, s=(self.patch_size, self.patch_size))
            if self.collect_diagnostics:
                with torch.no_grad():
                    base_spectrum = spectrum.detach() * self.fft_FSAS.detach()
                    self.last_diagnostics = {
                        "response_rms": delta.detach().square().mean().sqrt(),
                        "local_response_std": delta.detach().std((2, 3), unbiased=False).mean(),
                        "relative_spectral_update": (
                            (spectrum.detach() * delta.detach()).abs().square().mean().sqrt()
                            / base_spectrum.detach().abs().square().mean().sqrt().clamp_min(1e-8)),
                    }
        out = rearrange(out, "b c h w p q -> b c (h p) (w q)")
        out = self.norm(out)
        out = self.spatial(v) * out
        out = self.plain_channel(out) * out
        return self.project_out(out)


class StarIR(PaddedOfficialStarIR):
    def __init__(self, arm="dynamic", groups=8, hidden=24, response_limit=.5, **kwargs):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(arm="baseline", **kwargs)
        self.filter_arm = arm
        if arm != "baseline":
            with torch.random.fork_rng(devices=[]):
                for stage in (self.decoder_level1, self.decoder_level2):
                    for block in stage:
                        original = block.attn
                        replacement = ConditionalStarModule(original.dim, original.project_out.bias is not None,
                            arm, groups, hidden, response_limit)
                        missing = replacement.load_state_dict(original.state_dict(), strict=False)
                        if missing.unexpected_keys or any(not k.startswith("conditioner.") for k in missing.missing_keys):
                            raise RuntimeError("Unexpected StarModule migration mismatch")
                        block.attn = replacement

    def conditional_modules(self):
        return [module for module in self.modules() if isinstance(module, ConditionalStarModule)]

    @staticmethod
    def is_new_parameter(name):
        return ".attn.conditioner." in name

    def load_official(self, state):
        expected = {k for k in self.state_dict() if not self.is_new_parameter(k)}
        if set(state) != expected:
            raise RuntimeError("Expected complete PURE official StarIR state, not an experimental or partial checkpoint")
        result = self.load_state_dict(state, strict=False)
        if result.unexpected_keys or any(not self.is_new_parameter(k) for k in result.missing_keys):
            raise RuntimeError("Official StarIR migration mismatch")

    def set_audit_mode(self, mode):
        if mode not in AUDIT_MODES:
            raise ValueError(mode)
        if self.filter_arm == "baseline" and mode != "native":
            raise ValueError("Baseline has no conditional filter to intervene on")
        for module in self.conditional_modules():
            module.audit_mode = mode

    def diagnostics(self):
        records = [m.last_diagnostics for m in self.conditional_modules() if m.last_diagnostics]
        return {key: torch.stack([r[key] for r in records]).mean() for key in records[0]} if records else {}
