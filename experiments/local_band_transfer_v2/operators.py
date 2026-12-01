"""Local, prompt-conditioned cross-band restoration operator (Fre replacement)."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def haar_analysis(x: torch.Tensor):
    """Orthonormal critically-sampled 2-D Haar transform, ordered LL/LH/HL/HH."""
    height, width = x.shape[-2:]
    if height % 2 or width % 2:
        x = F.pad(x, (0, width % 2, 0, height % 2), mode="replicate")
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (
        (a + b + c + d) * 0.5,
        (a - b + c - d) * 0.5,
        (a + b - c - d) * 0.5,
        (a - b - c + d) * 0.5,
    ), (height, width)


def haar_synthesis(bands, original_size):
    ll, lh, hl, hh = bands
    a = (ll + lh + hl + hh) * 0.5
    b = (ll - lh + hl - hh) * 0.5
    c = (ll + lh - hl - hh) * 0.5
    d = (ll - lh - hl + hh) * 0.5
    out = ll.new_empty((*ll.shape[:-2], ll.shape[-2] * 2, ll.shape[-1] * 2))
    out[..., 0::2, 0::2], out[..., 0::2, 1::2] = a, b
    out[..., 1::2, 0::2], out[..., 1::2, 1::2] = c, d
    return out[..., :original_size[0], :original_size[1]]


class LocalCrossBandRefine(nn.Module):
    """Replace global low/high gating with local directional-band transfer.

    Restoration subbands are the only transferred values. Degraded-input
    subbands and the existing low/high guidance condition local compatibility;
    they do not replace the restoration values. No legacy FreRefine path is
    retained or called here.
    """

    def __init__(self, dim: int, in_channels: int = 3, prompt_enabled: bool = True):
        super().__init__()
        self.prompt_encoder = nn.Sequential(
            nn.Conv2d(in_channels, dim, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=True),
        )
        self.guide_encoder = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.GELU(),
        )
        self.value_proj = nn.Conv2d(dim, dim, 1, bias=False)
        hidden = max(dim // 16, 16)
        self.compatibility = nn.Sequential(
            nn.Conv2d(dim * 4, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=True),
        )
        update_hidden = max(dim // 4, 16)
        self.band_update = nn.Sequential(
            nn.Conv2d(dim * 3, update_hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(update_hidden, update_hidden, 3, padding=1,
                      groups=update_hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(update_hidden, dim, 1, bias=True),
        )
        self.band_embedding = nn.Parameter(torch.zeros(1, 4, dim, 1, 1))
        self.update_scale = nn.Parameter(torch.tensor(0.05))
        # A safe residual start; this does not preserve the old FreRefine
        # function, so initialization must still be audited before training.
        nn.init.zeros_(self.band_update[-1].weight)
        nn.init.zeros_(self.band_update[-1].bias)
        self.intervention = "native" if prompt_enabled else "no_prompt"
        self.latest_stats: dict[str, torch.Tensor] = {}

    def _get_prompt_bands(self, image, size):
        image = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
        bands, _ = haar_analysis(self.prompt_encoder(image))
        if self.intervention == "no_prompt":
            return tuple(torch.zeros_like(band) for band in bands)
        if self.intervention == "shuffle_prompt":
            h, w = bands[0].shape[-2:]
            shifts = (max(h // 2, 1), max(w // 2, 1))
            return tuple(torch.roll(band, shifts=shifts, dims=(-2, -1)) for band in bands)
        if self.intervention != "native":
            raise ValueError(f"Unknown prompt intervention: {self.intervention}")
        return bands

    def forward_with_context(self, low, high, *, image, restoration):
        value_bands, original_size = haar_analysis(restoration)
        prompt_bands = self._get_prompt_bands(image, original_size)
        guide_bands, _ = haar_analysis(self.guide_encoder(torch.cat((low, high), dim=1)))
        values = torch.stack(value_bands, dim=1)
        prompts = torch.stack(prompt_bands, dim=1)
        guides = torch.stack(guide_bands, dim=1)
        batch, _, channels, height, width = values.shape

        # Batch the 12 directed cross-band relations. This keeps the mechanism
        # local while avoiding dozens of tiny sequential convolution launches.
        target_ids = torch.arange(4, device=restoration.device).repeat_interleave(3)
        source_ids = torch.tensor(
            [source for target in range(4) for source in range(4) if source != target],
            device=restoration.device,
        )
        target = values.index_select(1, target_ids).reshape(batch * 12, channels, height, width)
        source = values.index_select(1, source_ids).reshape(batch * 12, channels, height, width)
        prompt = prompts.index_select(1, target_ids).reshape(batch * 12, channels, height, width)
        guide = guides.index_select(1, target_ids).reshape(batch * 12, channels, height, width)
        gates = torch.sigmoid(self.compatibility(torch.cat((target, source, prompt, guide), dim=1)))
        gates = gates.reshape(batch, 4, 3, channels, height, width)

        projected = self.value_proj(values.reshape(batch * 4, channels, height, width))
        projected = projected.reshape(batch, 4, channels, height, width)
        source_values = projected.index_select(1, source_ids).reshape(
            batch, 4, 3, channels, height, width
        )
        messages = (gates * source_values).sum(dim=2) / 3.0
        targets = values + self.band_embedding
        updates = self.band_update(torch.cat((
            targets.reshape(batch * 4, channels, height, width),
            messages.reshape(batch * 4, channels, height, width),
            guides.reshape(batch * 4, channels, height, width),
        ), dim=1)).reshape(batch, 4, channels, height, width)

        correction = haar_synthesis(tuple(updates.unbind(dim=1)), original_size)
        output = restoration + self.update_scale * correction
        self.latest_stats = {
            "update_rms": (self.update_scale.detach() * correction.detach()).square().mean().sqrt(),
            "state_rms": restoration.detach().square().mean().sqrt(),
            "compatibility_mean": gates.detach().mean(),
        }
        return output
