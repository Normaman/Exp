"""Current-subband recombination and encoder-subband compensation.

Adapted from the AFRM/SCB definitions in arXiv:2611.20522v1, not official
AFRNet code. Its wavelet down/up backbone and AFRBlock are NOT reproduced.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from experiments.local_band_transfer_v2.operators import haar_analysis, haar_synthesis

ARMS = ("afrm", "scb", "full")
AUDITS = ("native", "off", "no_recombination", "uniform_mix", "shuffle_mix",
          "no_compensation", "shuffle_encoder", "uniform_isa")


class AdaptiveFrequencyRecombination(nn.Module):
    """A spatially varying target-band x source-band matrix, shared over C."""

    def __init__(self, channels, grid_stride=4, initial_alpha=.02):
        super().__init__()
        if grid_stride < 1 or not 0 < initial_alpha < 1:
            raise ValueError("Positive grid stride and 0 < alpha < 1 required")
        self.grid_stride = grid_stride
        self.mix = nn.Conv2d(4 * channels, 16, 1)
        # Small but NONZERO, unlike the paper's zero/clipped scalar. This lets
        # the mixing predictor receive gradients from the first backward.
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(initial_alpha / (1 - initial_alpha))))

    def forward(self, bands, audit="native"):
        batch, count, channels, height, width = bands.shape
        if count != 4:
            raise ValueError("Expected LL/LH/HL/HH")
        pooled = F.adaptive_avg_pool2d(bands.reshape(batch, 4 * channels, height, width),
            (max(1, math.ceil(height / self.grid_stride)), max(1, math.ceil(width / self.grid_stride))))
        logits = self.mix(pooled)
        with torch.autocast(device_type=bands.device.type, enabled=False):
            coarse = logits.float().reshape(batch, 4, 4, *logits.shape[-2:]).softmax(dim=2)
            if audit == "uniform_mix":
                coarse = torch.full_like(coarse, .25)
            elif audit == "shuffle_mix":
                coarse = torch.roll(coarse, (max(coarse.shape[-2] // 2, 1),
                    max(coarse.shape[-1] // 2, 1)), dims=(-2, -1))
            weights = F.interpolate(coarse.reshape(batch, 16, *coarse.shape[-2:]),
                size=(height, width), mode="bilinear", align_corners=False).reshape(batch, 4, 4, height, width)
            alpha = self.alpha_logit.sigmoid()
            eye = torch.eye(4, device=bands.device, dtype=torch.float32)[None, :, :, None, None]
            matrix = eye + alpha * (weights - eye)
            if audit == "no_recombination":
                matrix = eye.expand_as(matrix)
            output = torch.einsum("bijhw,bjchw->bichw", matrix, bands.float())
        stats = dict(alpha=alpha.detach(),
            mix_spatial_std=weights.detach().flatten(-2).std(dim=-1, unbiased=False).mean(),
            cross_band_mass=(matrix.detach() * (1 - eye)).sum(2).mean())
        return output.to(bands.dtype), stats


class SubbandCompensation(nn.Module):
    """Encoder-only ISA: per image/head 4x4 attention, NOT spatial attention."""

    def __init__(self, channels, hidden=None, heads=4):
        super().__init__()
        hidden = hidden or max(8, min(channels // 4, 64))
        if hidden % heads:
            raise ValueError("Hidden channels must divide into attention heads")
        self.hidden, self.heads = hidden, heads
        self.embeddings = nn.ModuleList(nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU())
                                        for _ in range(4))
        self.qkv = nn.Conv2d(4 * hidden, 12 * hidden, 1, bias=False)
        self.qkv_local = nn.Conv2d(12 * hidden, 12 * hidden, 3, padding=1, groups=12 * hidden, bias=False)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.outputs = nn.ModuleList(nn.Conv2d(hidden, channels, 1, bias=False) for _ in range(4))
        # Do NOT zero both beta and output projection. Both are nonzero here;
        # small strengths limit, but do not hide, migration perturbations.
        self.beta = nn.Parameter(torch.full((1, 4, 1, 1, 1), .02))

    def forward(self, encoder_bands, audit="native"):
        batch, _, _, height, width = encoder_bands.shape
        embedded = torch.cat([layer(encoder_bands[:, i]) for i, layer in enumerate(self.embeddings)], dim=1)
        q, k, v = self.qkv_local(self.qkv(embedded)).chunk(3, dim=1)

        def tokens(value):
            return value.reshape(batch, 4, self.heads, self.hidden // self.heads, height, width).permute(
                0, 2, 1, 3, 4, 5).flatten(3)

        with torch.autocast(device_type=encoder_bands.device.type, enabled=False):
            query, key, value = (tokens(t).float() for t in (q, k, v))
            attention = (F.normalize(query, dim=-1) @ F.normalize(key, dim=-1).transpose(-2, -1)
                         * self.temperature.float()).softmax(dim=-1)
            if audit == "uniform_isa":
                attention = torch.full_like(attention, .25)
            message = (attention @ value).reshape(batch, self.heads, 4, self.hidden // self.heads,
                height, width).permute(0, 2, 1, 3, 4, 5).reshape(batch, 4, self.hidden, height, width)
        correction = torch.stack([layer(message[:, i].to(embedded.dtype))
                                  for i, layer in enumerate(self.outputs)], dim=1)
        correction = correction * self.beta
        if audit == "no_compensation":
            correction = correction * 0
        stats = dict(beta_abs=self.beta.detach().abs().mean(),
            isa_entropy=-(attention.detach() * attention.detach().clamp_min(1e-12).log()).sum(-1).mean(),
            compensation_rms=correction.detach().float().square().mean().sqrt())
        return correction, stats


class AFRFre(nn.Module):
    """No legacy FFT/CA/FreRefine; retain transferable output-scale interface."""

    def __init__(self, channels, arm="full"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.audit = arm, "native"
        # Construct both in the same order for every arm, then discard disabled
        # components. Corresponding enabled modules therefore have identical
        # seeded initial weights; no unused parameters remain in an ablation.
        afrm = AdaptiveFrequencyRecombination(channels)
        scb = SubbandCompensation(channels)
        self.afrm = afrm if arm in ("afrm", "full") else None
        self.scb = scb if arm in ("scb", "full") else None
        self.output = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.eye_(self.output.weight[:, :, 0, 0])
        # When initializing from AdaIR these receive original para2/para1.
        # The learned original skip gains are often ~0.007--0.03, NOT one.
        # Throwing away that scale is not a neutral module replacement.
        self.skip_scale = nn.Parameter(torch.ones(channels, 1, 1))
        self.change_scale = nn.Parameter(torch.ones(channels, 1, 1))
        self.latest_stats = {}

    def forward(self, current, encoder):
        if current.shape != encoder.shape:
            raise ValueError(f"Current/encoder must be aligned, got {current.shape}/{encoder.shape}")
        if self.audit == "off":
            self.latest_stats = dict(writeback_rms=current.new_zeros(()))
            return current * self.skip_scale
        current_bands, size = haar_analysis(current)
        bands = torch.stack(current_bands, dim=1)
        stats = {}
        if self.afrm is not None:
            bands, records = self.afrm(bands, self.audit)
            stats.update({"afrm_" + k: v for k, v in records.items()})
        if self.scb is not None:
            if self.audit == "shuffle_encoder":
                encoder = torch.roll(encoder, (max(encoder.shape[-2] // 2, 1),
                    max(encoder.shape[-1] // 2, 1)), dims=(-2, -1))
            memory, _ = haar_analysis(encoder)
            correction, records = self.scb(torch.stack(memory, dim=1), self.audit)
            bands = bands + correction
            stats.update({"scb_" + k: v for k, v in records.items()})
        restored = haar_synthesis(tuple(bands.unbind(1)), size)
        # Direct writeback of the reconstructed change; identity P initially.
        update = self.output(restored - current) * self.change_scale
        self.latest_stats = dict(stats, writeback_rms=update.detach().float().square().mean().sqrt())
        return current * self.skip_scale + update
