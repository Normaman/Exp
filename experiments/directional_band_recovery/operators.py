"""Full-C signed subband reconstruction, inspired by DAWN (ACM MM2023).

Reference: kuijiang94/DAWN commit81f074405d594a3fdafd32f109537d06f3afaf19,
DAWN/DAWN.py DAB/ORSNet. This is NOT DAWN/DAWN+ reproduction: feature-domain
three-scale adaptation, local LayerNorm, two units, no original composite loss.
The plain control uses the SAME trainable tensor shapes, with local self
processing instead of cross-branch directional subtraction. FLOPs differ.
Neither shared features nor subband predictions are certified rain/structure.
"""
import copy

import torch
from torch import nn

from net.model_original import LayerNorm
from experiments.local_band_transfer_v2.operators import haar_analysis, haar_synthesis

ARMS = ('plain', 'directional')
AUDITS = ('native', 'no_compensation', 'unpooled_compensation',
          'mean_compensation', 'shuffle_compensation', 'identity_restorer', 'bypass_fre')
DEPTH = 2


class LocalUnit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = LayerNorm(channels, 'WithBias')
        self.body = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels), nn.GELU(),
            nn.Conv2d(channels, channels, 1))

    def forward(self, value):
        return value + self.body(self.norm(value))


class CoordinateProjection(nn.Module):
    """DAWN-like axis gate, without BatchNorm/batch-dependent statistics.

    axis='width': pool width, retain row variation. axis='height': converse.
    axis=None is pixel-local capacity control, NOT an oriented projection.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 16)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, value, axis=None):
        if axis not in (None, 'width', 'height'):
            raise ValueError(axis)
        context = value if axis is None else value.mean(-1 if axis == 'width' else -2, keepdim=True)
        gate = self.expand(torch.nn.functional.gelu(self.reduce(context))).sigmoid()
        return value * gate


class DirectionStep(nn.Module):
    def __init__(self, channels, arm):
        super().__init__()
        self.arm = arm
        self.shared = LocalUnit(channels)
        self.vertical = LocalUnit(channels)
        self.horizontal = LocalUnit(channels)
        self.vertical_projection = CoordinateProjection(channels)
        self.horizontal_projection = CoordinateProjection(channels)

    def forward(self, shared, vertical, horizontal, mode='native'):
        shared = self.shared(shared)
        vertical, horizontal = self.vertical(vertical), self.horizontal(horizontal)
        if self.arm == 'plain':
            # Same projectors, local SELF input; ordinary within-band updates.
            dv = self.vertical_projection(vertical)
            dh = self.horizontal_projection(horizontal)
            sign = 1
        else:
            # The common path supplies CONTENT to subtract, not a QK matrix.
            axis_v, axis_h = ('width', 'height') if mode != 'unpooled_compensation' else (None, None)
            dv = self.vertical_projection(shared, axis_v)
            dh = self.horizontal_projection(shared, axis_h)
            sign = -1
        if mode == 'no_compensation':
            dv, dh = torch.zeros_like(dv), torch.zeros_like(dh)
        elif mode == 'mean_compensation':
            dv, dh = dv.mean((-2, -1), keepdim=True).expand_as(dv), dh.mean((-2, -1), keepdim=True).expand_as(dh)
        elif mode == 'shuffle_compensation':
            shifts = (max(1, dv.shape[-2] // 2), max(1, dv.shape[-1] // 3))
            dv, dh = dv.roll(shifts, (-2, -1)), dh.roll(shifts, (-2, -1))
        return shared, vertical + sign * dv, horizontal + sign * dh, dv, dh


class DirectionalCore(nn.Module):
    def __init__(self, channels, arm, depth=DEPTH):
        super().__init__()
        if arm not in ARMS or depth < 1:
            raise ValueError((arm, depth))
        self.arm, self.audit_mode, self.collect_diagnostics = arm, 'native', False
        # FULL C in every reconstructed band, not a narrow shared value bottleneck.
        self.shared_embed = nn.Conv2d(4 * channels, channels, 1)
        self.vertical_embed = nn.Conv2d(channels, channels, 1)
        self.horizontal_embed = nn.Conv2d(channels, channels, 1)
        self.steps = nn.ModuleList(DirectionStep(channels, arm) for _ in range(depth))
        self.low_correction = nn.Conv2d(channels, channels, 3, padding=1)
        self.diagonal_correction = nn.Conv2d(channels, channels, 3, padding=1)
        self.vertical_readout = nn.Conv2d(channels, channels, 1)
        self.horizontal_readout = nn.Conv2d(channels, channels, 1)
        self.latest_stats = {}

    def reconstruct_bands(self, bands):
        # Helper order: LL, column-difference, row-difference, HH. Here names
        # denote the varying coordinate, NOT visual edge orientation. Restore
        # in that same order; DAWN/library LH/HL sign conventions differ.
        low, horizontal, vertical, diagonal = bands
        shared = self.shared_embed(torch.cat(tuple(bands), 1))
        vertical = self.vertical_embed(vertical)
        horizontal = self.horizontal_embed(horizontal)
        corrections = []
        for step in self.steps:
            shared, vertical, horizontal, dv, dh = step(shared, vertical, horizontal, self.audit_mode)
            corrections.extend((dv, dh))
        restored = (low - self.low_correction(shared), self.horizontal_readout(horizontal),
                    self.vertical_readout(vertical), diagonal - self.diagonal_correction(shared))
        if self.collect_diagnostics:
            with torch.no_grad():
                self.latest_stats = dict(
                    compensation_rms=torch.stack([v.detach().float().square().mean() for v in corrections]).mean().sqrt(),
                    compensation_spatial_std=torch.stack([v.detach().float().std((-2, -1), unbiased=False).mean() for v in corrections]).mean(),
                    band_update_rms=torch.stack([(a.detach().float()-b.detach().float()).square().mean() for a,b in zip(restored,bands)]).mean().sqrt())
        return restored

    def forward(self, current):
        if self.audit_mode not in AUDITS:
            raise ValueError(self.audit_mode)
        if self.audit_mode == 'identity_restorer':
            self.latest_stats = {}
            return current
        bands, size = haar_analysis(current.float())
        restored = self.reconstruct_bands(bands)
        return haar_synthesis(restored, size).to(current.dtype)


class RecoveryFre(nn.Module):
    def __init__(self, old, arm):
        super().__init__()
        self.para1 = nn.Parameter(old.para1.detach().clone())
        self.para2 = nn.Parameter(old.para2.detach().clone())
        channels = self.para1.numel()
        self.core = DirectionalCore(channels, arm)
        # Retain only a LINEAR weight initialization, not old FreRefine or CA.
        self.output = copy.deepcopy(old.frequency_refine.proj)

    def forward(self, image, current):
        del image  # Compatibility signature only: no raw-image FFT guide.
        if self.core.audit_mode == 'bypass_fre':
            return current
        return self.para1 * self.output(self.core(current)) + self.para2 * current
