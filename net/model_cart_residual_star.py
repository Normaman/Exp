"""Single-operator ablation: replace ONLY residual expert 1 (context).

StarIR inspiration: https://github.com/c-yn/StarIR/blob/main/All_in_One/net/model.py
This is a bottleneck expert adaptation, not StarIR or its complete StarBlock.
The carrier, other three experts, quality router and losses remain unchanged.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from net.model_cart_residual import AdaIR as ResidualAdaIR, ResidualExpert
from net.model_original import LayerNorm


class WindowSpectralFilter(nn.Module):
    """Shared real per-channel 8x8 frequency response; NOT image-wise routing.

    Pad right/bottom in feature coordinates, then crop back exactly. Padding
    is reflection/replication, not circular extension; filtering within each
    FFT window itself still has periodic boundary behavior.
    Non-overlapping learned windows can STILL cause internal seams: padding
    correctness is not a guarantee of artifact-free trained outputs.
    """

    def __init__(self, channels, window_size=8):
        super().__init__()
        if channels < 1 or window_size < 2:
            raise ValueError("Require channels >= 1 and window_size >= 2")
        self.channels = channels
        self.window_size = window_size
        self.response = nn.Parameter(torch.ones(channels, 1, 1, window_size, window_size // 2 + 1))

    def forward(self, value):
        if value.ndim != 4 or value.shape[1] != self.channels or min(value.shape[-2:]) < 1:
            raise ValueError("Expected nonempty BCHW features with matching channels")
        batch, channels, height, width = value.shape
        window = self.window_size
        pad_h, pad_w = (-height) % window, (-width) % window
        # FFT is FP32 even under AMP. Half-precision FFT has shape restrictions
        # and the spectral response should not be quantized during filtering.
        with torch.autocast(device_type=value.device.type, enabled=False):
            padded = value.float()
            if pad_w:
                padded = F.pad(padded, (0, pad_w, 0, 0),
                               mode="reflect" if pad_w < width else "replicate")
            if pad_h:
                padded = F.pad(padded, (0, 0, 0, pad_h),
                               mode="reflect" if pad_h < height else "replicate")
            rows, columns = padded.shape[-2] // window, padded.shape[-1] // window
            patches = padded.reshape(batch, channels, rows, window, columns, window)
            patches = patches.permute(0, 1, 2, 4, 3, 5)
            spectrum = torch.fft.rfft2(patches, dim=(-2, -1))
            restored = torch.fft.irfft2(spectrum * self.response.float(),
                                       s=(window, window), dim=(-2, -1))
            restored = restored.permute(0, 1, 2, 4, 3, 5).reshape(
                batch, channels, rows * window, columns * window)
            return restored[:, :, :height, :width]


class StarSpatialFrequency(nn.Module):
    """Window spectrum x gated spatial features, followed by channel modulation."""

    def __init__(self, hidden):
        super().__init__()
        self.to_hidden = nn.Conv2d(hidden, 2 * hidden, 1, bias=False)
        self.to_hidden_dw = nn.Conv2d(2 * hidden, 2 * hidden, 3, padding=1,
                                    groups=2 * hidden, bias=False)
        self.spectral = WindowSpectralFilter(hidden)
        self.norm = LayerNorm(hidden, "WithBias")
        self.spatial_gate = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.channel_modulation = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                                nn.Conv2d(hidden, hidden, 1, bias=False))
        self.project_out = nn.Conv2d(hidden, hidden, 1, bias=False)

    def forward(self, value):
        frequency, spatial = self.to_hidden_dw(self.to_hidden(value)).chunk(2, dim=1)
        frequency = self.norm(self.spectral(frequency))
        spatial = spatial * self.spatial_gate(spatial).sigmoid()
        combined = frequency * spatial
        # Residual-adaptation difference from original StarIR: center the
        # multiplier at ONE. Its original unconstrained, near-zero initial
        # multiplier attenuated this newly added frozen-carrier branch's output
        # projection gradient by orders of magnitude in the full-size preflight.
        # This is not a sigmoid probability or an image-conditioned FFT mask.
        combined = combined * (1 + self.channel_modulation(combined))
        return self.project_out(combined)


class StarResidualExpert(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.kind = "star"
        self.norm = LayerNorm(2 * dim, "WithBias")
        self.down = nn.Conv2d(2 * dim, hidden, 1)
        self.operator = StarSpatialFrequency(hidden)
        self.up = nn.Conv2d(hidden, dim, 1)
        # Only this output projection is zero. Do not also zero CMU or spectral
        # response: doing so could block the initial correction gradient.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, low, high):
        value = F.gelu(self.down(self.norm(torch.cat((low, high), dim=1))))
        return self.up(F.gelu(self.operator(value)))


class AdaIR(ResidualAdaIR):
    def __init__(self, *args, residual_mode="routed", **kwargs):
        if residual_mode not in {"single", "uniform", "specialize", "routed"}:
            raise ValueError(f"Unsupported Star residual mode: {residual_mode}")
        # Build exactly the same base bank first so unchanged expert/router
        # initial tensors also agree under the same RNG seed. For single,
        # measure the NEW routed budget before replacing it by one branch.
        super().__init__(*args, residual_mode="routed" if residual_mode == "single" else residual_mode, **kwargs)
        dim = self.fre2.para1.shape[0]
        bank = self.residual_bank
        bank.experts[1] = StarResidualExpert(dim, max(4, dim // 8))
        if residual_mode == "single":
            budget = sum(p.numel() for p in bank.parameters())
            width = max(1, round((budget - 5 * dim) / (3 * dim + 11)))
            bank.experts = nn.ModuleList([ResidualExpert(dim, width, "general")])
            bank.router = None
        bank.mode = residual_mode
        self.configure_residual_trainability()
