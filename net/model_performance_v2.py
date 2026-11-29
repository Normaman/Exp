"""AdaIR with spatially aligned, adaptive Haar frequency modulation.

This revision keeps the full original MDTA/GDFN backbone.  Compared with the
first performance variant, it reconstructs wavelet bands with the inverse Haar
transform instead of resizing coefficient maps, gives the adaptive gates a
usable gradient at initialization, and preserves an exact identity skip.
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
    """Spatially aligned directional-wavelet modulation at one decoder scale."""

    def __init__(self, dim: int, num_heads: int, bias: bool, in_dim: int = 3):
        super().__init__()
        self.image_embed = nn.Conv2d(
            in_dim, dim, kernel_size=3, stride=1, padding=1, bias=False
        )

        # Inverse Haar reconstruction already combines the three high-frequency
        # bands, so both projections operate on C channels rather than expanding
        # the high branch to 3C channels.
        self.low_project = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.high_project = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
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

        # Predict bounded, channel-wise LL/LH/HL/HH gains.  Small non-zero
        # weights retain a near-identity start while making the gates dependent
        # on the input from the first optimization step.
        hidden = max(dim // 8, 16)
        self.band_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, dim * 4, kernel_size=1, bias=True),
        )
        nn.init.normal_(self.band_gate[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.band_gate[-1].bias)

        # Five times the v1 scale prevents the adaptive branch's gradients from
        # vanishing during short screening runs.  The fixed identity path keeps
        # the original decoder feature intact at every stage of training.
        self.frequency_scale = nn.Parameter(torch.full((dim, 1, 1), 5e-2))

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

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh

    @staticmethod
    def _haar_reconstruct(
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        """Invert the orthonormal Haar transform and remove decomposition pad."""

        x00 = (ll + lh + hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll - lh - hl + hh) * 0.5

        top = torch.stack((x00, x01), dim=-1).flatten(-2)
        bottom = torch.stack((x10, x11), dim=-1).flatten(-2)
        restored = torch.stack((top, bottom), dim=-2).flatten(-3, -2)
        height, width = output_size
        return restored[..., :height, :width]

    def forward(self, image: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        height, width = feature.shape[-2:]
        image = F.interpolate(
            image,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        embedded = self.image_embed(image)
        ll, lh, hl, hh = self._haar_decompose(embedded)

        batch, channels = embedded.shape[:2]
        gate_logits = self.band_gate(embedded)
        gates = 1.0 + 0.5 * torch.tanh(gate_logits)
        gates = gates.reshape(batch, 4, channels, 1, 1)

        zeros = torch.zeros_like(ll)
        low = self._haar_reconstruct(
            ll * gates[:, 0], zeros, zeros, zeros, (height, width)
        )
        high = self._haar_reconstruct(
            zeros,
            lh * gates[:, 1],
            hl * gates[:, 2],
            hh * gates[:, 3],
            (height, width),
        )

        projected_low = self.low_project(low)
        projected_high = self.high_project(high)

        # Channel-normalized cross attention is largely insensitive to a
        # channel-wise amplitude gate.  Retain a direct frequency residual so
        # the band predictor receives a useful learning signal instead of being
        # attenuated by every normalization/projection on the attention path.
        direct_frequency = projected_low + projected_high
        low = self.channel_cross_low(projected_low, feature)
        high = self.channel_cross_high(projected_high, feature)
        aggregate = self.frequency_refine(low, high)
        modulated = self.channel_cross_aggregate(feature, aggregate)
        return feature + (modulated + direct_frequency) * self.frequency_scale


class AdaIR(OriginalAdaIR):
    """Full-capacity AdaIR backbone with the revised Haar modulation block."""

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
                dim * 2**3,
                num_heads=heads[2],
                bias=bias,
                in_dim=inp_channels,
            )
            self.fre2 = FreModule(
                dim * 2**2,
                num_heads=heads[2],
                bias=bias,
                in_dim=inp_channels,
            )
            self.fre3 = FreModule(
                dim * 2**1,
                num_heads=heads[2],
                bias=bias,
                in_dim=inp_channels,
            )
