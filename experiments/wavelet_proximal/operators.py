"""Feature-domain, tied-dictionary proximal iterations. NOT a paper reproduction.

Haar only supplies an invertible coordinate system. Sparsity is NOT a clean/rain
label. This module has no raw RGB guide, attention, directional subtraction,
teacher branch, learned bypass gamma, or independent analysis/synthesis weights.
"""
import copy
import math

import torch
from torch import nn
import torch.nn.functional as F

from experiments.local_band_transfer_v2.operators import haar_analysis, haar_synthesis

ARMS = ('no_shrink', 'conditional')
AUDITS = ('native', 'no_shrink', 'mean_threshold', 'shuffle_threshold',
          'one_step', 'no_feedback', 'identity_restorer', 'bypass_fre')
DEPTH = 2


def pack_bands(bands):
    # Channel-major: each group contains ALL FOUR bands of its feature channels.
    return torch.stack(tuple(bands), dim=2).flatten(1, 2)


def unpack_bands(value):
    if value.shape[1] % 4:
        raise ValueError('Expected four equally sized bands')
    return tuple(value.reshape(value.shape[0], -1, 4, *value.shape[-2:]).unbind(2))


def soft_threshold(value, threshold):
    return value.sign() * F.relu(value.abs() - threshold)


class TiedDictionary(nn.Module):
    """D is conv_transpose2d; D^T is conv2d with the EXACT same weights.

    A detached conservative operator-norm bound controls the step size. For
    each spatial offset, ||W||_2 <= sqrt(||W^T W||_inf); triangle inequality
    across offsets also bounds the zero-padded convolution at arbitrary H/W.
    This is not a power-iteration estimate and needs no SVD or per-image solve.
    """
    def __init__(self, channels):
        super().__init__()
        self.groups = math.gcd(channels, 8)
        # Prefer groups of eight feature channels, not eight groups total.
        self.groups = channels // self.groups
        self.width = 4 * channels // self.groups
        self.weight = nn.Parameter(torch.zeros(4 * channels, self.width, 3, 3))
        hadamard = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1],
                                [1, 1, -1, -1], [1, -1, -1, 1]]) * .5
        # Dense cross-band transform from update zero, no near-zero exit layer.
        center = torch.block_diag(*([hadamard] * (self.width // 4)))
        with torch.no_grad():
            self.weight[:, :, 1, 1].copy_(center.repeat(self.groups, 1))

    def analysis(self, value):
        return F.conv2d(value, self.weight, padding=1, groups=self.groups)

    def synthesis(self, codes):
        return F.conv_transpose2d(codes, self.weight, padding=1, groups=self.groups)

    @torch.no_grad()
    def lipschitz_bound(self):
        blocks = self.weight.detach().float().reshape(self.groups, self.width, self.width, 9).permute(0, 3, 1, 2)
        gram = blocks.transpose(-1, -2) @ blocks
        per_offset = gram.abs().sum(-1).amax(-1).clamp_min(0.).sqrt()
        return (per_offset.sum(-1).square() * 1.0001 + 1e-6).clamp_min(1e-6)


class ProximalCore(nn.Module):
    def __init__(self, channels, arm='conditional', depth=DEPTH):
        super().__init__()
        if arm not in ARMS or depth < 1:
            raise ValueError((arm, depth))
        self.arm, self.depth = arm, depth
        self.audit_mode, self.collect_diagnostics, self.fitting = 'native', False, False
        self.dictionary = TiedDictionary(channels)
        groups, width = self.dictionary.groups, self.dictionary.width
        self.step_logits = nn.Parameter(torch.full((depth, groups), math.log(.9 / .1)))
        self.log_lambda = nn.Parameter(torch.full((depth, groups, width), math.log(math.expm1(.02))))
        # Input-only blind local condition; no GT, task ID or known noise sigma.
        self.condition = nn.Sequential(
            nn.Conv2d(4 * channels, 4 * groups, 1, groups=groups), nn.GELU(),
            nn.Conv2d(4 * groups, 4 * groups, 3, padding=1, groups=4 * groups), nn.GELU(),
            nn.Conv2d(4 * groups, depth * groups, 1, groups=groups))
        self.latest_stats = {}

    def _thresholds(self, observed):
        b, _, h, w = observed.shape
        groups, width = self.dictionary.groups, self.dictionary.width
        # Fixed within a forward pass; detach scale to avoid reducing threshold
        # merely by manipulating the scale denominator during backpropagation.
        scale = observed.detach().reshape(b, groups, width, h, w).square().mean(2)
        scale = F.avg_pool2d(scale, 3, stride=1, padding=1, count_include_pad=False).add(1e-8).sqrt()
        context = self.condition(observed).reshape(b, groups, self.depth, h, w).permute(2, 0, 1, 3, 4)
        modulation = .5 + context.sigmoid()
        if self.audit_mode == 'mean_threshold':
            modulation = modulation.mean((-2, -1), keepdim=True).expand_as(modulation)
            scale = scale.mean((-2, -1), keepdim=True).expand_as(scale)
        elif self.audit_mode == 'shuffle_threshold':
            shifts = (max(1, h // 2), max(1, w // 3))
            modulation = modulation.roll(shifts, (-2, -1))
            scale = scale.roll(shifts, (-2, -1))
        lam = F.softplus(self.log_lambda)[:, None, :, :, None, None]
        lam = lam * scale[None, :, :, None] * modulation[:, :, :, None]
        # Both arms share parameter shapes AND fitting path. Multiplication
        # rather than branch skipping leaves explicit zero gradients in control.
        enabled = not (self.fitting or self.arm == 'no_shrink' or self.audit_mode == 'no_shrink')
        return lam.flatten(2, 3) * float(enabled), modulation

    def forward(self, current):
        if self.audit_mode not in AUDITS:
            raise ValueError(self.audit_mode)
        if self.audit_mode == 'identity_restorer':
            return current
        # All solver algebra FP32 even under mixed precision; external backbone
        # stays AMP. Avoid BF16 cancellation in the representation residual.
        with torch.autocast(device_type=current.device.type, enabled=False):
            bands, size = haar_analysis(current.float())
            observed = pack_bands(bands)
            lambdas, modulation = self._thresholds(observed)
            bound = self.dictionary.lipschitz_bound()
            steps = .99 * self.step_logits.sigmoid() / bound[None]
            steps = steps.repeat_interleave(self.dictionary.width, dim=1)[:, None, :, None, None]
            codes = torch.zeros_like(observed)
            count = 1 if self.audit_mode == 'one_step' else self.depth
            errors, thresholds, zeros = [], [], []
            for index in range(count):
                residual = observed - self.dictionary.synthesis(codes)
                gradient = self.dictionary.analysis(residual)
                if self.audit_mode == 'no_feedback' and index > 0:
                    gradient = gradient * 0.
                threshold = steps[index] * lambdas[index]
                codes = soft_threshold(codes + steps[index] * gradient, threshold)
                if self.collect_diagnostics:
                    with torch.no_grad():
                        errors.append((observed - self.dictionary.synthesis(codes)).square().mean().sqrt())
                        thresholds.append(threshold.mean())
                        zeros.append((codes == 0).float().mean())
            restored = self.dictionary.synthesis(codes)
            if self.collect_diagnostics:
                with torch.no_grad():
                    self.latest_stats = dict(
                        reconstruction_residual_rms=errors[-1].detach(),
                        first_residual_rms=errors[0].detach(),
                        threshold_mean=torch.stack(thresholds).mean().detach(),
                        zero_code_fraction=torch.stack(zeros).mean().detach(),
                        condition_spatial_std=modulation.std((-2, -1), unbiased=False).mean().detach(),
                        band_update_rms=(restored-observed).square().mean().sqrt().detach(),
                        step_min=steps.min().detach(), step_max=steps.max().detach(),
                        dictionary_bound_max=bound.max().detach())
            return haar_synthesis(unpack_bands(restored), size).to(current.dtype)


class RecoveryFre(nn.Module):
    def __init__(self, old, arm):
        super().__init__()
        self.para1 = nn.Parameter(old.para1.detach().clone())
        self.para2 = nn.Parameter(old.para2.detach().clone())
        self.core = ProximalCore(self.para1.numel(), arm)
        # Only a linear initialization; this is NOT old FreRefine or tail CA.
        self.output = copy.deepcopy(old.frequency_refine.proj)

    def forward(self, image, current):
        del image
        if self.core.audit_mode == 'bypass_fre':
            return current
        return self.para1 * self.output(self.core(current)) + self.para2 * current
