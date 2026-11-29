"""Decoder-conditioned local encoder-feature selection, without projections.

Copied from the tested generic selector prototype; no StarIR backbone import.
local/match have identical active capacity; scores are NOT clean confidence.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


AUDIT_MODES = ("native", "bypass", "uniform", "shuffle")


class LocalSelector(nn.Module):
    def __init__(self, channels, groups=4, descriptor_dim=8, kernel_size=3,
                 center_bias=4., compatibility_weight=.5):
        super().__init__()
        self.groups, self.descriptor_dim, self.kernel_size = groups, descriptor_dim, kernel_size
        self.compatibility_weight = compatibility_weight
        features = groups * descriptor_dim
        def projection():
            return nn.Sequential(nn.Conv2d(channels, features, 1),
                                 nn.Conv2d(features, features, 3, padding=1, groups=features))
        self.q, self.k = projection(), projection()
        self.logits = nn.Conv2d(2 * features, groups * kernel_size ** 2, 1)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(2.)))
        prior = torch.zeros(1, groups, kernel_size ** 2, 1, 1)
        prior[:, :, kernel_size ** 2 // 2] = center_bias
        self.register_buffer("prior", prior, persistent=False)

    def prepare(self, decoder, encoder):
        q, k = self.q(decoder.float()), self.k(encoder.float())
        b, _, h, w = q.shape
        logits = self.logits(torch.cat((q, k), 1)).reshape(b, self.groups, self.kernel_size ** 2, h, w)
        radius = self.kernel_size // 2
        return q, F.pad(k, (radius,) * 4, mode="replicate"), logits

    def rows(self, q, padded_k, logits, top, bottom, mode):
        b, _, _, width = q.shape
        g, d, k = self.groups, self.descriptor_dim, self.kernel_size
        scores = logits[:, :, :, top:bottom]
        if mode == "match":
            query = q[:, :, top:bottom].reshape(b, g, d, 1, bottom-top, width)
            neighbor = F.unfold(padded_k[:, :, top:bottom+k-1], k)
            neighbor = neighbor.reshape(b, g, d, k*k, bottom-top, width)
            dot = (query * neighbor).sum(2)
            qnorm = query.square().sum(2).add(1e-6).sqrt()
            knorm = neighbor.square().sum(2).add(1e-6).sqrt()
            cosine = dot / (qnorm * knorm)
            # Cosine alone discards magnitude. This additional term measures
            # compatibility in a LEARNED coordinate system, not physical noise.
            mismatch = (qnorm.log() - knorm.log()).abs().clamp(max=4.)
            scores = scores + cosine - self.compatibility_weight * mismatch
        elif mode != "local":
            raise ValueError(mode)
        temperature = self.log_temperature.exp().clamp(.1, 10.)
        return (scores * temperature + self.prior).softmax(2)


class SkipAggregation(nn.Module):
    def __init__(self, channels, mode, groups=4, descriptor_dim=8, kernel_size=3,
                 row_chunk=16, center_bias=4., compatibility_weight=.5):
        super().__init__()
        if mode not in ("local", "match") or groups < 1 or channels % groups:
            raise ValueError("Valid mode and groups dividing feature channels required")
        if descriptor_dim < 1 or kernel_size < 3 or kernel_size % 2 != 1 or row_chunk < 1:
            raise ValueError("Positive descriptor/chunk dimensions and odd kernel >=3 required")
        if not math.isfinite(center_bias) or not math.isfinite(compatibility_weight) or compatibility_weight < 0:
            raise ValueError("Finite center bias/nonnegative compatibility weight required")
        self.n_feat, self.mode = channels, mode
        self.groups, self.kernel_size, self.row_chunk = groups, kernel_size, row_chunk
        self.matcher = LocalSelector(channels, groups, descriptor_dim, kernel_size, center_bias, compatibility_weight)
        self.register_buffer("fusion_progress", torch.tensor(0.))
        self._progress = 0.
        self.audit_mode, self.collect_diagnostics, self.last_diagnostics = "native", False, {}

    def set_progress(self, value):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Migration progress must be in [0,1]")
        self._progress = float(value)
        self.fusion_progress.fill_(value)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._progress = float(self.fusion_progress)
        if not 0 <= self._progress <= 1:
            raise RuntimeError("Invalid native migration progress")

    def _aggregate_rows(self, padded, weights, top, bottom, width):
        b, c = padded.shape[:2]
        g, k = self.groups, self.kernel_size
        value = None
        # Shifted slices are views. Avoid a materialized B*C*K*K*H*W value
        # tensor; row chunks also bound descriptor-unfold peak at inference.
        for offset in range(k*k):
            dy, dx = divmod(offset, k)
            neighbor = padded[:, :, top+dy:bottom+dy, dx:dx+width]
            neighbor = neighbor.reshape(b, g, c//g, bottom-top, width)
            term = neighbor * weights[:, :, offset, None]
            value = term if value is None else value + term
        return value.reshape(b, c, bottom-top, width)

    def forward(self, decoder, encoder):
        if decoder.shape != encoder.shape:
            raise ValueError("Skip inputs must already be aligned in channels and spatial scale")
        if self.audit_mode not in AUDIT_MODES:
            raise ValueError(self.audit_mode)
        if self._progress == 0. or self.audit_mode == "bypass":
            return encoder
        b, c, h, w = encoder.shape
        g, k, radius = self.groups, self.kernel_size, self.kernel_size // 2
        with torch.autocast(device_type=encoder.device.type, enabled=False):
            q, padded_key, logits = self.matcher.prepare(decoder, encoder)
            padded_value = F.pad(encoder.float(), (radius,) * 4, mode="replicate")
            shuffled = None
            if self.audit_mode == "shuffle":
                shuffled = torch.cat([self.matcher.rows(q, padded_key, logits, y, min(y+self.row_chunk, h), self.mode)
                                      for y in range(0, h, self.row_chunk)], 3)
                shuffled = shuffled.roll((max(1, h//2), max(1, w//3)), (3, 4))
            outputs, sums, squares, entropy = [], None, None, None
            for y in range(0, h, self.row_chunk):
                bottom = min(y+self.row_chunk, h)
                if self.audit_mode == "uniform":
                    weights = encoder.new_full((b, g, k*k, bottom-y, w), 1/(k*k), dtype=torch.float32)
                elif shuffled is not None:
                    weights = shuffled[:, :, :, y:bottom]
                else:
                    weights = self.matcher.rows(q, padded_key, logits, y, bottom, self.mode)
                outputs.append(self._aggregate_rows(padded_value, weights, y, bottom, w))
                if self.collect_diagnostics:
                    a = weights.detach()
                    sw, sq = a.sum((3, 4)), a.square().sum((3, 4))
                    ent = -(a * a.clamp_min(1e-12).log()).sum()
                    sums = sw if sums is None else sums+sw
                    squares = sq if squares is None else squares+sq
                    entropy = ent if entropy is None else entropy+ent
            selected = torch.cat(outputs, 2)
            # A FIXED transient migration only. Once progress=1 no original
            # encoder bypass survives; choosing center remains a learned option.
            selected = encoder.float() + self._progress * (selected-encoder.float())
            if self.collect_diagnostics:
                self.last_diagnostics = dict(
                    center_weight=(sums[:, :, k*k//2]/(h*w)).mean(),
                    entropy=entropy/(b*g*h*w*math.log(k*k)),
                    spatial_weight_std=(squares/(h*w)-(sums/(h*w)).square()).clamp_min(0).sqrt().mean(),
                    skip_update_ratio=(selected.detach()-encoder.detach()).square().mean().sqrt()
                        / encoder.detach().float().square().mean().sqrt().clamp_min(1e-8),
                    migration=encoder.new_tensor(self._progress),
                )
        return selected.to(encoder.dtype)
