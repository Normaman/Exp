"""Local multi-band residual transfer for AdaIR's frequency refinement."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from net.model_original import FreRefine


def haar_analysis(x: torch.Tensor):
    """Critically sampled orthonormal 2-D Haar decomposition (LL/LH/HL/HH)."""
    h, w = x.shape[-2:]
    pad_h, pad_w = h % 2, w % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    bands = (
        (a + b + c + d) * 0.5,
        (a - b + c - d) * 0.5,
        (a + b - c - d) * 0.5,
        (a - b - c + d) * 0.5,
    )
    return bands, (h, w)


def haar_synthesis(bands, original_size):
    """Exact inverse of :func:`haar_analysis`, cropping any padded edge."""
    ll, lh, hl, hh = bands
    a = (ll + lh + hl + hh) * 0.5
    b = (ll - lh + hl - hh) * 0.5
    c = (ll + lh - hl - hh) * 0.5
    d = (ll - lh - hl + hh) * 0.5
    out = ll.new_empty((*ll.shape[:-2], ll.shape[-2] * 2, ll.shape[-1] * 2))
    out[..., 0::2, 0::2] = a
    out[..., 0::2, 1::2] = b
    out[..., 1::2, 0::2] = c
    out[..., 1::2, 1::2] = d
    h, w = original_size
    return out[..., :h, :w]


class LocalBandTransferRefine(FreRefine):
    """Original FreRefine carrier plus a zero-initialized local band update.

    The four wavelet bands of the restoration state carry values. A separate
    degraded-image prompt conditions local, position-dependent transfer gates;
    it never becomes the value tensor. The original FreRefine result is kept as
    a stable carrier so initialization exactly reproduces pretrained AdaIR.
    """

    def __init__(self, carrier: FreRefine, dim: int, in_channels: int = 3,
                 prompt_enabled: bool = True):
        super().__init__(dim)
        # Reuse, rather than reinitialize, all pretrained carrier parameters.
        self.SpatialGate = carrier.SpatialGate
        self.ChannelGate = carrier.ChannelGate
        self.proj = carrier.proj
        hidden = max(dim // 16, 16)
        self.prompt_encoder = nn.Sequential(
            nn.Conv2d(in_channels, dim, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=True),
        )
        self.value_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.local_gate = nn.Sequential(
            nn.Conv2d(dim * 3, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=True),
        )
        delta_hidden = max(dim // 4, 16)
        self.delta_proj = nn.Sequential(
            nn.Conv2d(dim * 2, delta_hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(delta_hidden, delta_hidden, 3, padding=1,
                      groups=delta_hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(delta_hidden, dim, 1, bias=True),
        )
        self.band_embedding = nn.Parameter(torch.zeros(1, 4, dim, 1, 1))
        self.residual_scale = nn.Parameter(torch.tensor(0.05))
        nn.init.zeros_(self.delta_proj[-1].weight)
        nn.init.zeros_(self.delta_proj[-1].bias)
        self.intervention = "native" if prompt_enabled else "no_prompt"
        self.latest_stats: dict[str, torch.Tensor] = {}

    def _prompt(self, image: torch.Tensor, size: tuple[int, int]):
        image = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
        prompt = self.prompt_encoder(image)
        prompt_bands, _ = haar_analysis(prompt)
        if self.intervention == "no_prompt":
            return tuple(torch.zeros_like(p) for p in prompt_bands)
        if self.intervention == "shuffle_prompt":
            h, w = prompt_bands[0].shape[-2:]
            shifts = (max(h // 2, 1), max(w // 2, 1))
            return tuple(torch.roll(p, shifts=shifts, dims=(-2, -1)) for p in prompt_bands)
        if self.intervention != "native":
            raise ValueError(f"Unknown local-band prompt intervention: {self.intervention}")
        return prompt_bands

    def forward_with_context(self, low, high, *, image, restoration):
        # Exact original behavior for legacy callers and the baseline arm.
        base = super().forward(low, high)
        value_bands, size = haar_analysis(restoration)
        prompt_bands = self._prompt(image, size)
        projected = tuple(self.value_proj(band) for band in value_bands)
        updates = []
        gate_means = []
        for target_idx, target in enumerate(value_bands):
            message = torch.zeros_like(target)
            for source_idx, source in enumerate(projected):
                if source_idx == target_idx:
                    continue
                gate = torch.sigmoid(self.local_gate(torch.cat((
                    target,
                    value_bands[source_idx],
                    prompt_bands[target_idx],
                ), dim=1)))
                message = message + gate * source
                gate_means.append(gate.detach().mean())
            message = message / 3.0
            target_with_embedding = target + self.band_embedding[:, target_idx]
            updates.append(self.delta_proj(torch.cat((target_with_embedding, message), dim=1)))

        delta = haar_synthesis(tuple(updates), size)
        result = base + self.residual_scale * delta
        self.latest_stats = {
            "residual_rms": (self.residual_scale.detach() * delta.detach()).square().mean().sqrt(),
            "carrier_rms": base.detach().square().mean().sqrt(),
            "gate_mean": torch.stack(gate_means).mean() if gate_means else base.new_zeros(()),
        }
        return result
