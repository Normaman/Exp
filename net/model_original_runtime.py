"""Runtime-optimized, training-equivalent original AdaIR.

For a 128x128 training patch, the original frequency modules operate at
16x16, 32x32, and 64x64. The original mask is therefore identically zero
because ``size // 128 == 0``. In that case FFT -> IFFT is mathematically the
identity, so this module returns ``abs(embedded)`` and a zero low-frequency
branch directly. Larger feature maps keep the exact original FFT path.
"""

from __future__ import annotations

import torch

from net.model_original import AdaIR as OriginalAdaIR
from net.model_original import FreModule as OriginalFreModule


class FreModule(OriginalFreModule):
    def fft(self, x: torch.Tensor, n: int = 128):
        height, width = x.shape[-2:]
        if height <= n or width <= n:
            embedded = self.conv1(x)
            return embedded.abs(), torch.zeros_like(embedded)
        return super().fft(x, n=n)


class AdaIR(OriginalAdaIR):
    """Original full-capacity AdaIR with an equivalent small-feature fast path."""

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

