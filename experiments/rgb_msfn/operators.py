"""DRSformer-style MSFN and its parameter-matched single-scale control.

Architecture reference (CVPR 2023): https://arxiv.org/abs/2303.11950
https://github.com/cschenxiang/DRSformer/blob/main/basicsr/models/archs/DRSformer_arch.py

This is an independent implementation of the published MSFN topology, not
an extra residual branch. The enclosing AdaIR block owns norm and residual.
The single-scale control replaces both 5x5 convolutions with 3x3 convolutions
and increases hidden width to match parameter count as closely as integers allow.
Neither the control nor the full model is a reproduction of DRSformer.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def parameter_count(dim, hidden, second_kernel, bias=False):
    # Two 1x1 projections; two depthwise and two 2:1 grouped convolutions.
    return hidden * (4 * dim + 4 * (9 + second_kernel ** 2) + 8 * int(bias)) + dim * int(bias)


def matched_single_width(dim, hidden, bias=False):
    target = parameter_count(dim, hidden, 5, bias)
    estimate = (target - dim * int(bias)) / (4 * dim + 72 + 8 * int(bias))
    candidates = {max(1, math.floor(estimate)), max(1, math.ceil(estimate))}
    return min(candidates, key=lambda h: (abs(parameter_count(dim, h, 3, bias) - target), h))


class MixedScaleFFN(nn.Module):
    def __init__(self, dim, expansion=2.66, bias=False, mode="multi"):
        super().__init__()
        if mode not in {"single", "multi"} or dim < 1 or expansion <= 0:
            raise ValueError("Expected positive dimensions and single/multi mode")
        reference_hidden = max(1, int(dim * expansion))
        hidden = (matched_single_width(dim, reference_hidden, bias)
                  if mode == "single" else reference_hidden)
        kernel = 3 if mode == "single" else 5
        self.mode, self.hidden = mode, hidden
        self.project_in = nn.Conv2d(dim, 2 * hidden, 1, bias=bias)
        self.branch3 = nn.Conv2d(2 * hidden, 2 * hidden, 3, padding=1,
                                 groups=2 * hidden, bias=bias)
        self.branch_other = nn.Conv2d(2 * hidden, 2 * hidden, kernel, padding=kernel // 2,
                                      groups=2 * hidden, bias=bias)
        self.mix3 = nn.Conv2d(2 * hidden, hidden, 3, padding=1, groups=hidden, bias=bias)
        self.mix_other = nn.Conv2d(2 * hidden, hidden, kernel, padding=kernel // 2,
                                   groups=hidden, bias=bias)
        self.project_out = nn.Conv2d(2 * hidden, dim, 1, bias=bias)

    def forward(self, x):
        value = self.project_in(x)
        a, b = F.relu(self.branch3(value)).chunk(2, 1)
        c, d = F.relu(self.branch_other(value)).chunk(2, 1)
        left = F.relu(self.mix3(torch.cat((a, c), 1)))
        right = F.relu(self.mix_other(torch.cat((b, d), 1)))
        return self.project_out(torch.cat((left, right), 1))

    def profile(self, height=192, width=192):
        parameters = sum(p.numel() for p in self.parameters())
        # Conv MACs only; excludes normalization, activations, concatenation,
        # memory movement, and the rest of AdaIR. Bias adds are not MACs.
        weights = sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Conv2d))
        return dict(hidden=self.hidden, parameters=parameters,
                    conv_macs=weights * height * width)
