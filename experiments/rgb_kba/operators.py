"""KBA-inspired grouped kernel mixing, implemented with native PyTorch.

Reference: KBNet, https://arxiv.org/abs/2303.02881 and
https://github.com/zhangyi-3/KBNet. This is an independent adaptation, not
KBBlock_s: coefficients are softmax-normalized and may use two frequency
features. No KBNet implementation or custom backward is copied.

Mixing the responses of linear kernel bases is algebraically equivalent to
applying their pixel-wise mixed kernel. Grouped convolutions avoid materializing
a B*H*W*C*C*k*k tensor or a full-resolution unfold buffer.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class KernelBasisAggregation(nn.Module):
    def __init__(self, channels, bases=8, groups=4, kernel_size=3):
        super().__init__()
        if channels % groups or kernel_size % 2 != 1:
            raise ValueError("Channels must divide into groups; kernel size must be odd")
        self.channels, self.bases, self.groups = channels, bases, groups
        self.kernel_size = kernel_size
        per_group = channels // groups
        self.weight = nn.Parameter(torch.empty(groups, bases, per_group, per_group,
                                               kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(groups, bases, per_group))
        nn.init.kaiming_uniform_(self.weight.view(channels * bases, per_group,
                                                kernel_size, kernel_size), a=math.sqrt(5))

    def forward(self, features, coefficients):
        batch, channels, height, width = features.shape
        if channels != self.channels or coefficients.shape != (batch, self.bases, height, width):
            raise ValueError("Kernel bases and coefficient dimensions do not match")
        responses = F.conv2d(features, self.weight.flatten(0, 2), self.bias.flatten(),
                             padding=self.kernel_size // 2, groups=self.groups)
        responses = responses.reshape(batch, self.groups, self.bases,
                                      channels // self.groups, height, width)
        return torch.einsum("bgmchw,bmhw->bgchw", responses,
                            coefficients.to(responses.dtype)).flatten(1, 2)


class LocalCorrection(nn.Module):
    def __init__(self, channels, mode, width=24, bases=8, groups=4):
        super().__init__()
        if mode not in {"conv", "cross", "high"}:
            raise ValueError(mode)
        self.mode = mode
        self.latest_stats = {}
        if mode == "conv":
            # At C=96 this has 19,752 parameters, vs 20,360 for KBA.
            self.features = nn.Sequential(
                nn.Conv2d(2 * channels, width, 1), nn.GELU(),
                nn.Conv2d(width, 2 * width, 3, padding=1), nn.GELU())
            self.output = nn.Conv2d(2 * width, channels, 1)
        else:
            self.features = nn.Sequential(nn.Conv2d(channels, width, 1), nn.GELU())
            self.condition = nn.Sequential(
                nn.Conv2d(2 * channels, width, 1), nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU(),
                nn.Conv2d(width, bases, 1))
            self.aggregate = KernelBasisAggregation(width, bases, groups)
            self.output = nn.Conv2d(width, channels, 1)
        # Only one zero factor: output learns immediately; earlier layers get
        # gradients after output starts learning. Do not also zero a multiplier.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, low, high):
        if low.shape != high.shape:
            raise ValueError("Expected low/high features with identical shapes")
        if self.mode == "conv":
            value = self.features(torch.cat((low, high), 1))
        else:
            # Same architecture and initial parameters in both KBA controls.
            # Duplicating H excludes all L information without dead parameters.
            context = low if self.mode == "cross" else high
            coefficients = self.condition(torch.cat((context, high), 1)).float().softmax(1)
            value = self.aggregate(self.features(high), coefficients)
        delta = self.output(value)
        with torch.no_grad():
            self.latest_stats = {
                "local_correction_rms": delta.float().square().mean().sqrt(),
                "local_high_rms": high.float().square().mean().sqrt(),
            }
            if self.mode != "conv":
                self.latest_stats["local_basis_entropy"] = (
                    -(coefficients * coefficients.clamp_min(1e-12).log()).sum(1).mean())
        return delta
