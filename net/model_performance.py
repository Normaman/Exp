"""Performance-oriented AdaIR.

This variant keeps the full original MDTA/GDFN backbone and replaces only the
non-differentiable FFT split with a directional, input-adaptive Haar module.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_original import (
    AdaIR as OriginalAdaIR,
    Chanel_Cross_Attention,
    FreRefine,
)


class FreModule(nn.Module):
    """Directional wavelet frequency modulation for one decoder scale."""

    def __init__(self, dim: int, num_heads: int, bias: bool, in_dim: int = 3):
        super().__init__()
        self.image_embed = nn.Conv2d(
            in_dim, dim, kernel_size=3, stride=1, padding=1, bias=False
        )

        # Keep low/high/fusion projections independent: their roles differ.
        self.low_project = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.high_project = nn.Conv2d(dim * 3, dim, kernel_size=1, bias=bias)
        self.channel_cross_low = Chanel_Cross_Attention(
            dim, num_head=num_heads, bias=bias
        )
        self.channel_cross_high = Chanel_Cross_Attention(
            dim, num_head=num_heads, bias=bias
        )
        self.channel_cross_aggregate = Chanel_Cross_Attention(
            dim, num_head=num_heads, bias=bias
        )
        self.frequency_refine = FreRefine(dim)

        # Predict one channel-wise gate for LL/LH/HL/HH from each input image.
        hidden = max(dim // 8, 16)
        self.band_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, dim * 4, kernel_size=1, bias=True),
        )
        # 2*sigmoid(0)=1: begin as an identity weighting while remaining adaptive.
        nn.init.zeros_(self.band_gate[-1].weight)
        nn.init.zeros_(self.band_gate[-1].bias)

        # A small non-zero LayerScale lets the new branch learn on the first step.
        self.frequency_scale = nn.Parameter(torch.full((dim, 1, 1), 1e-2))
        self.identity_scale = nn.Parameter(torch.ones(dim, 1, 1))

    @staticmethod
    def _haar_decompose(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pad_h = x.shape[-2] % 2
        pad_w = x.shape[-1] % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        # Orthonormal Haar transform. Signs and directions are intentionally kept.
        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh

    def forward(self, image: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        height, width = feature.shape[-2:]
        image = F.interpolate(
            image, size=(height, width), mode="bilinear", align_corners=False
        )
        embedded = self.image_embed(image)
        ll, lh, hl, hh = self._haar_decompose(embedded)

        batch, channels = embedded.shape[:2]
        gates = 2.0 * torch.sigmoid(self.band_gate(embedded))
        gates = gates.reshape(batch, 4, channels, 1, 1)
        ll = ll * gates[:, 0]
        lh = lh * gates[:, 1]
        hl = hl * gates[:, 2]
        hh = hh * gates[:, 3]

        def resize(band: torch.Tensor) -> torch.Tensor:
            return F.interpolate(
                band, size=(height, width), mode="bilinear", align_corners=False
            )

        low = self.low_project(resize(ll))
        high = self.high_project(
            torch.cat((resize(lh), resize(hl), resize(hh)), dim=1)
        )

        low = self.channel_cross_low(low, feature)
        high = self.channel_cross_high(high, feature)
        aggregate = self.frequency_refine(low, high)
        modulated = self.channel_cross_aggregate(feature, aggregate)
        return (
            modulated * self.frequency_scale
            + feature * self.identity_scale
        )


class AdaIR(OriginalAdaIR):
    """Full-capacity AdaIR backbone with directional wavelet modulation."""

    def __init__(
        self,
        inp_channels: int = 3,
        out_channels: int = 3,
        dim: int = 48,
        num_blocks: list[int] = [4, 6, 6, 8],
        num_refinement_blocks: int = 4,
        heads: list[int] = [1, 2, 4, 8],
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        LayerNorm_type: str = "WithBias",
        decoder: bool = True,
    ):
        super().__init__(
            inp_channels=inp_channels,
            out_channels=out_channels,
            dim=dim,
            num_blocks=num_blocks,
            num_refinement_blocks=num_refinement_blocks,
            heads=heads,
            ffn_expansion_factor=ffn_expansion_factor,
            bias=bias,
            LayerNorm_type=LayerNorm_type,
            decoder=decoder,
        )
        if decoder:
            self.fre1 = FreModule(
                dim * 2**3, num_heads=heads[2], bias=bias, in_dim=inp_channels
            )
            self.fre2 = FreModule(
                dim * 2**2, num_heads=heads[2], bias=bias, in_dim=inp_channels
            )
            self.fre3 = FreModule(
                dim * 2**1, num_heads=heads[2], bias=bias, in_dim=inp_channels
            )

