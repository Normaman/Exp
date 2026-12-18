"""Directional finite differences with valid edges and their exact adjoints."""

import torch
from torch import nn
from torch.nn import functional as F

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
MODES = ("native", "bypass", "uniform", "direction_shuffle")


def edge_pads(dy, dx):
    start = (max(-dx, 0), max(dx, 0), max(-dy, 0), max(dy, 0))
    end = (start[1], start[0], start[3], start[2])
    return start, end


def inner(value, pads):
    left, right, top, bottom = pads
    return value[..., top:value.shape[-2] - bottom, left:value.shape[-1] - right]


def difference(value, direction):
    start, end = edge_pads(*direction)
    return F.pad(inner(value, end) - inner(value, start), start)


def adjoint(value, direction):
    start, end = edge_pads(*direction)
    valid = inner(value, start)
    return F.pad(valid, end) - F.pad(valid, start)


class Writeback(nn.Module):
    def __init__(self, channels, arm, width=24):
        super().__init__()
        self.arm = arm
        self.mode = "native"
        self.collect = False
        self.statistics = {}
        # AFEM E3, HINT-minus-AFEM E3, and the current decoder signal.
        self.context = nn.Sequential(
            nn.Conv2d(3 * channels, width, 1),
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.GELU(),
        )
        self.gates = nn.Conv2d(width + 3 * len(DIRECTIONS), len(DIRECTIONS), 1)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)
        # Exact original RGB output at initialization. The output weight
        # learns first, after which gradients reach the gate predictor.
        nn.init.zeros_(self.output.weight)

    def forward(self, source, candidate, decoder):
        if self.mode == "bypass":
            return source
        delta = candidate - source
        details = [difference(delta, direction) for direction in DIRECTIONS]
        evidence = [
            difference(value, direction).abs().mean(1, keepdim=True)
            for direction in DIRECTIONS
            for value in (source, delta, decoder)
        ]
        context = self.context(torch.cat((source, delta, decoder), 1))
        weights = self.gates(torch.cat((context, *evidence), 1)).sigmoid()
        if self.arm == "uniform" or self.mode == "uniform":
            weights = weights.float().mean((1, 2, 3), keepdim=True).to(weights.dtype)
            weights = weights.expand(-1, len(DIRECTIONS), -1, -1)
        elif self.mode == "direction_shuffle":
            weights = weights.roll(1, dims=1)
        # Synthesis with matched adjoints has zero response to a constant
        # candidate difference and does not wrap across the image boundary.
        payload = sum(
            adjoint(detail * weights[:, i:i + 1], direction)
            for i, (detail, direction) in enumerate(zip(details, DIRECTIONS))
        ) / (4 * len(DIRECTIONS))
        update = self.output(payload)
        if self.collect:
            w = weights.detach().float()
            self.statistics = {
                "writeback_rms": update.detach().float().square().mean().sqrt(),
                "gate_mean": w.mean(),
                "gate_spatial_std": w.var((2, 3), unbiased=False).sqrt().mean(),
                "gate_direction_std": w.var(1, unbiased=False).sqrt().mean(),
            }
        return source + update
