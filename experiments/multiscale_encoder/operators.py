"""Context pyramids and content-carrying local aggregation; no clean inputs."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class ContextStage(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.project = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.local = nn.Sequential(nn.Conv2d(outgoing, outgoing, 3, padding=1, groups=outgoing),
                                   nn.GELU(), nn.Conv2d(outgoing, outgoing, 1))

    def forward(self, x):
        # A box prefilter suppresses some high frequencies, not an ideal anti-alias filter.
        x = self.project(F.avg_pool2d(x, 2))
        return x + self.local(x)


class ContextEncoder(nn.Module):
    def __init__(self, image_channels, width):
        super().__init__()
        self.stages = nn.ModuleList([ContextStage(image_channels, width),
                                    ContextStage(width, 2*width), ContextStage(2*width, 4*width)])

    def forward(self, image):
        values = []
        for stage in self.stages:
            image = stage(image)
            values.append(image)
        return values


def mixer(incoming, hidden, outgoing):
    return nn.Sequential(nn.Conv2d(incoming, hidden, 1), nn.GELU(),
                         nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),
                         nn.Conv2d(hidden, outgoing, 1))


class ScaleFusion(nn.Module):
    """Same-scale + coarse context, followed by a zero-initialized residual.

    conditioned: local normalized weights select detail-derived values.
    conv: ordinary local processing of concatenated detail and context.
    Control hidden width minimizes the active parameter count difference.
    """
    def __init__(self, channels, context_channels, coarse_channels, arm):
        super().__init__()
        if arm not in ('conv', 'conditioned'):
            raise ValueError(arm)
        self.arm = arm
        self.channels = channels
        self.groups = math.gcd(channels, 8)
        self.context_project = nn.Conv2d(context_channels+coarse_channels, channels, 1)
        hidden = max(8, channels//2)
        if arm == 'conditioned':
            # A constant value bias cancels in aggregate(value)-value; omit it.
            self.value = nn.Conv2d(channels, channels, 1, bias=False)
            self.local = mixer(2*channels, hidden, 9*self.groups)
        else:
            target = sum(p.numel() for p in nn.Conv2d(channels, channels, 1, bias=False).parameters())
            target += sum(p.numel() for p in mixer(2*channels, hidden, 9*self.groups).parameters())
            # Parameter count for mixer(2C,h,C), including all biases.
            width = min(range(1, 4*channels+1), key=lambda h: abs((3*channels+11)*h+channels-target))
            self.local = mixer(2*channels, width, channels)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.output.weight)
        self.audit_mode = 'native'
        self.capture = False
        self.cache = None

    def forward(self, detail, context, coarse):
        if self.audit_mode == 'bypass':
            return detail
        if self.audit_mode == 'same_scale':
            coarse = torch.zeros_like(coarse)
        coarse = F.interpolate(coarse, size=detail.shape[-2:], mode='bilinear', align_corners=False)
        condition = self.context_project(torch.cat((context, coarse), 1))
        if self.audit_mode == 'shuffle':
            condition = torch.roll(condition, (max(1, detail.shape[-2]//2),
                                                max(1, detail.shape[-1]//2)), (-2, -1))
        local = self.local(torch.cat((detail, condition), 1))
        if self.arm == 'conditioned':
            batch, channels, height, width = detail.shape
            # Replication defines an explicit boundary policy; no invalid zero neighbours.
            value = self.value(detail)
            patches = F.unfold(F.pad(value, (1, 1, 1, 1), mode='replicate'), 3)
            patches = patches.reshape(batch, self.groups, channels//self.groups, 9, height, width)
            weights = local.reshape(batch, self.groups, 9, height, width).float().softmax(2).to(value.dtype)
            aggregate = (patches*weights[:, :, None]).sum(3).reshape_as(value)
            correction = self.output(aggregate-value)
        else:
            correction = self.output(local)
        if self.capture:
            rms = lambda x: x.detach().float().square().mean().sqrt()
            self.cache = dict(correction_rms=rms(correction),
                              relative_change=rms(correction)/rms(detail).clamp_min(1e-8))
        return detail+correction
