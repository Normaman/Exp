"""Generalize original FreRefine to a unified sampled-value sum.

Original gates are retained as the CENTER coefficient prior, not a separate
old-module bypass. Off-center coefficients and offsets start at zero. There
is no functional fitting, extra tiny gamma, attention, wavelet or auxiliary
loss. This is inspired by deformable sampling (e.g. SADT), not its reproduction.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from net.model_original import LayerNorm

ARMS = ('fixed', 'deformable')
AUDITS = ('native', 'zero_offsets', 'mean_offsets', 'shuffle_offsets',
          'zero_coefficients', 'center_only', 'no_condition', 'shuffle_condition')
OFFSETS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
CENTER = OFFSETS.index((0, 0))


def bilinear_values(value, y, x):
    """B,G,C,H,W values and B,G,R,W,J pixel coordinates -> B,G,C,R,W,J.

    Border replication, no cross-image/group mixing. Pixel-coordinate gather
    avoids normalized-grid roundoff: integer positions return exact values.
    Derivatives w.r.t. coordinates are the usual bilinear interpolation ones.
    At an integer kink the forward-cell derivative is used, not a guarantee
    of differentiability at that kink. No compiled CUDA extension required.
    """
    b, groups, channels, height, width = value.shape
    if y.shape != x.shape or y.shape[:2] != (b, groups):
        raise ValueError('Invalid sampling coordinate shapes')
    y, x = y.clamp(0, height - 1), x.clamp(0, width - 1)
    y0, x0 = y.floor().long(), x.floor().long()
    y1, x1 = (y0 + 1).clamp_max(height - 1), (x0 + 1).clamp_max(width - 1)
    wy, wx = (y - y0).unsqueeze(2), (x - x0).unsqueeze(2)
    flat = value.flatten(-2)
    def take(yy, xx):
        index = (yy * width + xx).flatten(2).unsqueeze(2).expand(-1, -1, channels, -1)
        return flat.gather(-1, index).reshape(b, groups, channels, *y.shape[2:])
    v00, v01, v10, v11 = take(y0, x0), take(y0, x1), take(y1, x0), take(y1, x1)
    # Increment form is exactly v00 at integer coordinates, including borders.
    return v00 + wx * (v01 - v00) + wy * ((v10 - v00) + wx * (v11 - v10 - v01 + v00))


class SamplingFields(nn.Module):
    def __init__(self, channels, groups=4, max_offset=4.):
        super().__init__()
        if channels % groups or max_offset <= 0:
            raise ValueError('Divisible channel groups and positive offset bound required')
        self.groups, self.max_offset = groups, float(max_offset)
        width = max(16, min(64, channels // 4))
        self.norm = LayerNorm(3 * channels, 'WithBias')
        self.context = nn.Sequential(nn.Conv2d(3 * channels, width, 1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU())
        self.coefficient_head = nn.Conv2d(width, 2 * groups * len(OFFSETS), 1)
        self.offset_head = nn.Conv2d(width, 2 * groups * len(OFFSETS) * 2, 1)
        for layer in (self.coefficient_head, self.offset_head):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, current, low, high, mode, deformable):
        condition = self.norm(torch.cat((current, low, high), 1))
        if mode == 'no_condition':
            condition = condition * 0
        context = self.context(condition)
        if mode == 'shuffle_condition':
            context = context.roll((max(1, context.shape[-2] // 2), max(1, context.shape[-1] // 3)), (-2, -1))
        b, _, h, w = current.shape
        coefficients = self.coefficient_head(context).float().tanh().reshape(b, 2, self.groups, len(OFFSETS), h, w)
        if deformable:
            offsets = self.offset_head(context).float().tanh().reshape(b, 2, self.groups, len(OFFSETS), 2, h, w)
            offsets = offsets * self.max_offset
        else:
            offsets = coefficients.new_zeros((b, 2, self.groups, len(OFFSETS), 2, h, w))
        if mode in ('center_only', 'zero_coefficients'):
            coefficients = coefficients * 0
        if mode in ('center_only', 'zero_offsets'):
            offsets = offsets * 0
        elif mode == 'mean_offsets':
            offsets = offsets.mean((-2, -1), keepdim=True).expand_as(offsets)
        elif mode == 'shuffle_offsets':
            offsets = offsets.roll((max(1, h // 2), max(1, w // 3)), (-2, -1))
        return coefficients, offsets


class SampledFreRefine(nn.Module):
    def __init__(self, previous, arm, groups=4, row_chunk=8, max_offset=4.):
        super().__init__()
        if arm not in ARMS or row_chunk < 1:
            raise ValueError('Valid arm and positive row chunk required')
        channels = previous.proj.in_channels
        self.arm, self.groups, self.row_chunk = arm, groups, row_chunk
        # These exact trained components generate center priors inside ONE sum.
        self.SpatialGate = copy.deepcopy(previous.SpatialGate)
        self.ChannelGate = copy.deepcopy(previous.ChannelGate)
        self.proj = copy.deepcopy(previous.proj)
        self.sampling = SamplingFields(channels, groups, max_offset)
        self.register_buffer('point_offsets', torch.tensor(OFFSETS).float())
        center = torch.zeros(len(OFFSETS)); center[CENTER] = 1
        self.register_buffer('center_mask', center)
        self.audit_mode, self.collect_diagnostics, self.latest_stats = 'native', False, {}

    def _piece(self, value, prior, coefficients, offsets, start, stop):
        b, c, h, w = value.shape
        g, j = self.groups, len(OFFSETS)
        with torch.autocast(device_type=value.device.type, enabled=False):
            # Coordinates are in FEATURE pixels; no normalized-grid conversion.
            move = offsets[..., start:stop, :].permute(0, 1, 4, 5, 2, 3)
            y = torch.arange(start, stop, device=value.device).float()[None, None, :, None, None]
            x = torch.arange(w, device=value.device).float()[None, None, None, :, None]
            yy = y + self.point_offsets[:, 0] + move[..., 0]
            xx = x + self.point_offsets[:, 1] + move[..., 1]
            samples = bilinear_values(value.float().reshape(b, g, c // g, h, w), yy, xx)
            delta = coefficients[..., start:stop, :].permute(0, 1, 3, 4, 2).unsqueeze(2)
            center_prior = prior.float().expand(b, c, h, w)[..., start:stop, :].reshape(b, g, c // g, stop - start, w)
            weights = delta + center_prior[..., None] * self.center_mask
            return (samples * weights).sum(-1).reshape(b, c, stop - start, w)

    def _aggregate(self, value, prior, coefficients, offsets):
        parts = []
        for start in range(0, value.shape[-2], self.row_chunk):
            stop = min(start + self.row_chunk, value.shape[-2])
            def piece(v, p, a, d, start=start, stop=stop):
                return self._piece(v, p, a, d, start, stop)
            args = (value, prior, coefficients, offsets)
            if torch.is_grad_enabled() and any(t.requires_grad for t in args):
                parts.append(checkpoint(piece, *args, use_reentrant=False))
            else:
                parts.append(piece(*args))
        # Match original per-band product rounding under autocast BEFORE L+H.
        return torch.cat(parts, -2).to(value.dtype)

    def forward_with_context(self, low, high, *, image, restoration):
        return self(restoration, low, high)

    def forward(self, current, low, high):
        if current.shape != low.shape or current.shape != high.shape:
            raise ValueError('Aligned S/L/H maps required')
        spatial_prior, channel_prior = self.SpatialGate(high), self.ChannelGate(low)
        coefficients, offsets = self.sampling(current, low, high, self.audit_mode, self.arm == 'deformable')
        restored_low = self._aggregate(low, spatial_prior, coefficients[:, 0], offsets[:, 0])
        restored_high = self._aggregate(high, channel_prior, coefficients[:, 1], offsets[:, 1])
        if self.collect_diagnostics:
            with torch.no_grad():
                neighbor = coefficients[:, :, :, [i for i in range(len(OFFSETS)) if i != CENTER]]
                self.latest_stats = dict(offset_absmean=offsets.abs().mean(), offset_max=offsets.abs().max(),
                    offset_spatial_std=offsets.std((-2, -1), unbiased=False).mean(),
                    neighbor_coefficient_absmean=neighbor.abs().mean(),
                    center_coefficient_delta_absmean=coefficients[:, :, :, CENTER].abs().mean(),
                    low_value_change_rms=(restored_low.float() - (low * spatial_prior).float()).square().mean().sqrt(),
                    high_value_change_rms=(restored_high.float() - (high * channel_prior).float()).square().mean().sqrt())
        return self.proj(restored_low + restored_high)
