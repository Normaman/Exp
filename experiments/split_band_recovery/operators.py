"""Separate center-preserving intra-band recovery and calibrated cross-band correction.

The operators act on signed Haar FEATURE bands, not semantic texture/degradation
classes. No original Fre internals, RGB restoration branch, or LL-only DC head.
"""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.local_band_transfer_v2.operators import haar_analysis, haar_synthesis
from experiments.target_band_differential.operators import local_moments

ARMS = ("intra", "local", "joint")
AUDITS = ("native", "no_cross", "no_intra", "uniform_intra", "uniform_cross",
          "shuffle_cross", "positive_cross", "no_calibration", "no_center",
          "no_ll_intra", "off")


class SplitBandRecovery(nn.Module):
    def __init__(self, channels, heads=4, arm="joint"):
        super().__init__()
        if arm not in ARMS or channels % heads:
            raise ValueError("Invalid split-band dimensions/arm")
        self.channels = self.value_width = channels
        self.heads, self.arm = heads, arm
        self.inner = max(2 * heads, (max(heads, channels // 2) // heads) * heads)
        self.offsets = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
        self.norm = nn.LayerNorm(channels)
        self.band_embedding = nn.Parameter(torch.empty(4, channels))
        nn.init.normal_(self.band_embedding, std=.02)
        self.matching = nn.Sequential(nn.Conv2d(channels, self.inner, 1, bias=False),
            nn.Conv2d(self.inner, self.inner, 3, padding=1, groups=self.inner), nn.GELU(),
            nn.Conv2d(self.inner, self.inner, 3, padding=1, groups=self.inner), nn.GELU())
        self.intra_queries = self.projections(self.inner, self.inner)
        self.intra_keys = self.projections(self.inner, self.inner)
        self.intra_values = self.projections(channels, channels)
        self.intra_outputs = self.projections(channels, channels)
        self.intra_temperature = nn.Parameter(torch.full((4, heads, 1, 1, 1), .69314718056))
        self.intra_bias = nn.Parameter(torch.zeros(4, heads, 8, 1, 1))
        self.zero_readouts(self.intra_outputs)
        # Construct identically before pruning so RNG consumption, including
        # subsequent Fre stages, is matched across arms. No dormant parameters
        # remain in the intra-only control.
        self.cross_queries = self.projections(self.inner, self.inner)
        self.cross_keys = self.projections(self.inner, self.inner)
        self.cross_values = self.projections(channels, channels)
        self.cross_outputs = self.projections(channels, channels)
        self.cross_temperature = nn.Parameter(torch.full((4, 1, heads, 1, 1, 1), .69314718056))
        # Three OTHER sources per target; no unused diagonal parameters.
        self.cross_bias = nn.Parameter(torch.zeros(4, 3, heads, 8, 1, 1))
        self.zero_readouts(self.cross_outputs)
        if arm == "intra":
            for name in ("cross_queries", "cross_keys", "cross_values", "cross_outputs",
                         "cross_temperature", "cross_bias"):
                delattr(self, name)
        self.audit, self.latest_stats = "native", {}

    @staticmethod
    def projections(in_channels, out_channels):
        return nn.ModuleList(nn.Conv2d(in_channels, out_channels, 1, bias=False) for _ in range(4))

    @staticmethod
    def zero_readouts(layers):
        for layer in layers:
            nn.init.zeros_(layer.weight)

    @staticmethod
    def neighbor(value, dy, dx):
        shape = value.shape
        h, w = shape[-2:]
        padded = F.pad(value.reshape(-1, 1, h, w), (1, 1, 1, 1), mode="replicate")
        return padded[:, :, 1+dy:1+dy+h, 1+dx:1+dx+w].reshape(shape)

    def valid_offsets(self, h, w, device):
        y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        return torch.stack([(y+dy >= 0) & (y+dy < h) & (x+dx >= 0) & (x+dx < w)
                            for dy, dx in self.offsets])

    @staticmethod
    def signed_weights(logits, valid, dims, uniform=False, positive=False):
        if uniform:
            value = torch.ones_like(logits) * valid
        elif positive:
            value = logits.clamp(-8, 8).exp() * valid
        else:
            value = logits.tanh() * valid
        return value / value.abs().sum(dims, keepdim=True).clamp_min(1e-6)

    def project(self, layers, feature, width, normalize=False):
        b, _, _, h, w = feature.shape
        value = torch.stack([layer(feature[:, i]) for i, layer in enumerate(layers)], 1).float()
        value = value.reshape(b, 4, self.heads, width // self.heads, h, w)
        return F.normalize(value, dim=3) if normalize else value

    @staticmethod
    def readout(layers, message):
        b, bands, heads, width, h, w = message.shape
        message = message.reshape(b, bands, heads*width, h, w)
        return torch.stack([layer(message[:, i]) for i, layer in enumerate(layers)], 1)

    def forward(self, current, writeback_scale=None):
        if self.audit not in AUDITS:
            raise ValueError(self.audit)
        bands, size = haar_analysis(current.float())
        z = torch.stack(bands, 1)
        b, _, c, h, w = z.shape
        descriptor = self.norm(z.permute(0, 1, 3, 4, 2)) + self.band_embedding[None, :, None, None]
        matching = self.matching(descriptor.permute(0, 1, 4, 2, 3).reshape(b*4, c, h, w))
        matching = matching.reshape(b, 4, self.inner, h, w)
        q = self.project(self.intra_queries, matching, self.inner, True)
        k = self.project(self.intra_keys, matching, self.inner, True)
        v = self.project(self.intra_values, z, c)
        valid = self.valid_offsets(h, w, current.device)
        with torch.autocast(device_type=current.device.type, enabled=False):
            scores = torch.stack([(q*self.neighbor(k, dy, dx)).sum(3) for dy, dx in self.offsets], 3)
            scores = scores*self.intra_temperature.clamp(-4, 4).exp()[None] + self.intra_bias[None]
            intra_weights = self.signed_weights(scores, valid[None, None, None], (3,),
                                                uniform=self.audit == "uniform_intra")
            # Explicit center response prevents every path becoming a high-pass
            # difference. This preserves constant coefficients, NOT clean detail
            # by semantic guarantee; learned readouts still decide their effect.
            intra = v if self.audit != "no_center" else torch.zeros_like(v)
            for index, (dy, dx) in enumerate(self.offsets):
                intra = intra + intra_weights[:, :, :, index, None] * (self.neighbor(v, dy, dx)-v)
            intra_update = self.readout(self.intra_outputs, intra)
            if self.audit == "no_ll_intra":
                intra_update = torch.cat((intra_update[:, :1]*0, intra_update[:, 1:]), 1)
            if self.audit in ("no_intra", "off"):
                intra_update = intra_update*0
            cross_update = torch.zeros_like(intra_update)
            cross = torch.zeros_like(v)
            cross_negative = z.new_zeros(())
            if self.arm != "intra":
                cq = self.project(self.cross_queries, matching.float(), self.inner, True)
                ck = self.project(self.cross_keys, matching.float(), self.inner, True)
                cv = self.project(self.cross_values, z, c)
                # local is a SAME-PARAMETER/SAME-COMPUTE capacity control:
                # three source slots receive the target band, never another band.
                sources = [[s for s in range(4) if s != t] if self.arm == "joint"
                           else [t, t, t] for t in range(4)]
                scores = []
                for dy, dx in self.offsets:
                    all_pairs = torch.einsum("bthdij,bshdij->btshij", cq, self.neighbor(ck, dy, dx))
                    scores.append(torch.stack([all_pairs[:, t, sources[t]] for t in range(4)], 1))
                scores = torch.stack(scores, 4)
                scores = scores*self.cross_temperature.clamp(-4, 4).exp()[None] + self.cross_bias[None]
                if self.audit == "shuffle_cross":
                    scores = scores.roll((max(1, h//2), max(1, w//3)), (-2, -1))
                weights = self.signed_weights(scores, valid[None, None, None, None], (2, 4),
                    uniform=self.audit == "uniform_cross", positive=self.audit == "positive_cross")
                valid_cross = valid[None, None, None, None].expand_as(weights)
                cross_negative = ((weights < 0) & valid_cross).sum()/valid_cross.sum().clamp_min(1)
                _, scale_source = local_moments(cv.reshape(b, 4, c, h, w))
                _, scale_target = local_moments(z)
                messages = [torch.zeros_like(cv[:, 0]) for _ in range(4)]
                for index, (dy, dx) in enumerate(self.offsets):
                    delta = self.neighbor(cv, dy, dx)-cv
                    if self.audit != "no_calibration":
                        delta = delta/scale_source.unsqueeze(2)
                    for t in range(4):
                        messages[t] = messages[t] + torch.einsum("bshij,bshdij->bhdij",
                            weights[:, t, :, :, index], delta[:, sources[t]])
                cross = torch.stack(messages, 1)
                if self.audit != "no_calibration":
                    cross = cross*scale_target.unsqueeze(2)
                cross_update = self.readout(self.cross_outputs, cross)
                if self.audit in ("no_cross", "off"):
                    cross_update = cross_update*0
            updates = intra_update + cross_update
            payload = haar_synthesis(tuple(updates.unbind(1)), size)
            with torch.no_grad():
                rms = lambda value: value.detach().float().square().mean().sqrt()
                self.latest_stats = dict(intra_message_rms=rms(intra), cross_message_rms=rms(cross),
                    intra_update_rms=rms(intra_update), cross_update_rms=rms(cross_update),
                    ll_intra_update_rms=rms(intra_update[:, 0]), detail_intra_update_rms=rms(intra_update[:, 1:]),
                    ll_cross_update_rms=rms(cross_update[:, 0]), detail_cross_update_rms=rms(cross_update[:, 1:]),
                    intra_negative_fraction=((intra_weights < 0) & valid[None, None, None]).sum()
                        /valid[None, None, None].expand_as(intra_weights).sum().clamp_min(1),
                    cross_negative_fraction=cross_negative, payload_rms=rms(payload))
                if writeback_scale is not None:
                    self.latest_stats.update(
                        intra_effective_update_rms=rms(writeback_scale*haar_synthesis(tuple(intra_update.unbind(1)), size)),
                        cross_effective_update_rms=rms(writeback_scale*haar_synthesis(tuple(cross_update.unbind(1)), size)))
        return payload.to(current.dtype)


class RecoveryFre(nn.Module):
    def __init__(self, old, arm="joint"):
        super().__init__()
        self.para1 = nn.Parameter(old.para1.detach().clone())
        self.para2 = nn.Parameter(old.para2.detach().clone())
        self.core = SplitBandRecovery(old.para1.numel(), arm=arm)

    def forward(self, image, current):
        payload = self.core(current, self.para1)
        update, skip = self.para1*payload, self.para2*current
        self.core.latest_stats.update(effective_update_rms=update.detach().float().square().mean().sqrt(),
            skip_writeback_rms=skip.detach().float().square().mean().sqrt())
        return skip+update
