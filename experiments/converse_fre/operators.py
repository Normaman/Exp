"""ConverseNet-inspired joint feature recovery, not a physical five-task model.

All spectral solves assume circular boundaries and spatially invariant
depthwise kernels. L/H are guide-CA features, not clean image subbands.
Independent implementation of the scale-one regularized least-squares idea:
https://arxiv.org/html/2508.09824v1 (equation7).
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from net.model_original import LayerNorm, FeedForward

ARMS = ('direct', 'inverse')
AUDITS = ('native', 'no_low', 'no_high', 'no_prior', 'shuffle_low',
          'shuffle_high', 'identity_kernels', 'direct_solver', 'strong_prior', 'bypass_core')
LAMBDA_FLOOR = .05


def kernel_spectrum(kernel, size):
    """Centered PSF -> circular-convolution OTF, including sizes smaller than K.

    Folding, rather than cropping a large PSF, gives the correct operator for
    tiny/odd feature grids. scatter_add keeps all kernel coefficients trainable.
    """
    if kernel.ndim != 3 or min(size) < 1:
        raise ValueError('Kernel CxKhxKw and positive feature dimensions required')
    h, w = size
    kh, kw = kernel.shape[-2:]
    yy = (torch.arange(kh, device=kernel.device) - kh // 2) % h
    xx = (torch.arange(kw, device=kernel.device) - kw // 2) % w
    index = (yy[:, None] * w + xx[None, :]).flatten()
    grid = kernel.new_zeros(kernel.shape[0], h * w).scatter_add(
        1, index[None].expand(kernel.shape[0], -1), kernel.flatten(1))
    return torch.fft.rfft2(grid.reshape(kernel.shape[0], h, w))


def fuse_observations(low, high, prior, kl, kh, regularization, *,
                      inverse=True, active=(True, True), use_prior=True):
    """Return solution, denominator and spectra for diagnostics.

    Inverse: min ||Kl*U-Ol||² + ||Kh*U-Oh||² + lambda||U-P||².
    Direct control: (Kl*Ol + Kh*Oh + lambda*P)/(number_active+lambda).
    Both arms execute both parameterized stems/kernel paths during training.
    An intervention removes a WHOLE observation term, including its denominator.
    """
    if low.shape != high.shape or low.shape != prior.shape or low.ndim != 4:
        raise ValueError('Three matching BCHW feature tensors required')
    if regularization.shape != (1, low.shape[1], 1, 1):
        raise ValueError('Regularization must be channel-wise 1xCx1x1')
    # Preserve double precision for mathematical tests, use FP32 for AMP inputs.
    dtype = torch.float64 if low.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=low.device.type, enabled=False):
        yl, yh, p = [torch.fft.rfft2(x.to(dtype)) for x in (low, high, prior)]
        fl, fh = [kernel_spectrum(k.to(dtype), low.shape[-2:])[None] for k in (kl, kh)]
        lam = regularization.to(dtype) if use_prior else regularization.to(dtype) * 0
        numerator = lam * p
        denominator = lam + torch.zeros_like(yl.real)
        for enabled, k, observation in zip(active, (fl, fh), (yl, yh)):
            if enabled:
                numerator = numerator + (k.conj() if inverse else k) * observation
                denominator = denominator + (k.abs().square() if inverse else 1.)
        # Only no_prior probes can lose the strict lambda lower bound.
        solution = torch.fft.irfft2(numerator / denominator.clamp_min(1e-8), s=low.shape[-2:])
    return solution, denominator, (fl, fh)


class FeatureStem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = LayerNorm(channels, 'WithBias')
        self.project_in = nn.Conv2d(channels, channels, 1)
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.project_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return x + self.project_out(F.gelu(self.local(F.gelu(self.project_in(self.norm(x))))))


class JointInverseRecovery(nn.Module):
    """Three NONZERO stems and a true shared inverse solution, no legacy gates.

    The direct arm has exactly the same parameter shapes/count/initial values.
    Both kernels start as exact deltas. They and lambda are frozen only during
    common migration. This gives matched arm functions, NOT source equivalence.
    No softmax or positivity constraint is imposed on the learned kernels.
    """
    def __init__(self, previous, arm, kernel_size=5):
        super().__init__()
        if arm not in ARMS or kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError('Known arm and positive odd kernel required')
        c = previous.proj.in_channels
        self.arm, self.channels = arm, c
        self.low_stem = FeatureStem(c)
        self.high_stem = FeatureStem(c)
        self.prior_stem = FeatureStem(c)
        delta = torch.zeros(c, kernel_size, kernel_size)
        delta[:, kernel_size // 2, kernel_size // 2] = 1
        self.kernel_low = nn.Parameter(delta.clone())
        self.kernel_high = nn.Parameter(delta.clone())
        self.register_buffer('identity_kernel', delta)
        self.log_regularization = nn.Parameter(torch.full((1, c, 1, 1), math.log(math.expm1(1. - LAMBDA_FLOOR))))
        self.project_out = copy.deepcopy(previous.proj)
        self.norm_ffn = LayerNorm(c, 'WithBias')
        self.ffn = FeedForward(c, 1.5, False)
        self.audit_mode = 'native'
        self.collect_diagnostics = False
        self.latest_stats = {}

    def regularization(self):
        return F.softplus(self.log_regularization) + LAMBDA_FLOOR

    def forward(self, current, low, high):
        if self.audit_mode not in AUDITS:
            raise ValueError(self.audit_mode)
        if low.shape != high.shape or low.shape != current.shape:
            raise ValueError('Matched current/guide shapes required')
        if self.audit_mode == 'bypass_core':
            return current
        if self.audit_mode in ('shuffle_low', 'shuffle_high'):
            shift = (max(1, current.shape[-2] // 2), max(1, current.shape[-1] // 3))
            if self.audit_mode == 'shuffle_low':
                low = low.roll(shift, (-2, -1))
            else:
                high = high.roll(shift, (-2, -1))
        ol, oh, prior = self.low_stem(low), self.high_stem(high), self.prior_stem(current)
        kl, kh = self.kernel_low, self.kernel_high
        if self.audit_mode == 'identity_kernels':
            kl = kh = self.identity_kernel
        lam = self.regularization()
        if self.audit_mode == 'strong_prior':
            lam = lam * 10
        inverse = self.arm == 'inverse' and self.audit_mode != 'direct_solver'
        recovered, denominator, spectra = fuse_observations(ol, oh, prior, kl, kh, lam,
            inverse=inverse, active=(self.audit_mode != 'no_low', self.audit_mode != 'no_high'),
            use_prior=self.audit_mode != 'no_prior')
        aggregate = self.project_out(recovered.to(current.dtype))
        result = aggregate + self.ffn(self.norm_ffn(aggregate))
        if self.collect_diagnostics:
            with torch.no_grad(), torch.autocast(device_type=current.device.type, enabled=False):
                u = torch.fft.rfft2(recovered.float())
                fl, fh = spectra
                rl = torch.fft.irfft2(fl * u, s=current.shape[-2:]) - ol.float()
                rh = torch.fft.irfft2(fh * u, s=current.shape[-2:]) - oh.float()
                self.latest_stats = dict(lambda_mean=lam.detach().mean(), lambda_min=lam.detach().min(),
                    kernel_low_delta_rms=(self.kernel_low - self.identity_kernel).detach().square().mean().sqrt(),
                    kernel_high_delta_rms=(self.kernel_high - self.identity_kernel).detach().square().mean().sqrt(),
                    denominator_min=denominator.detach().min(),
                    low_fit_rms=rl.square().mean().sqrt(), high_fit_rms=rh.square().mean().sqrt(),
                    prior_departure_rms=(recovered.float() - prior.float()).square().mean().sqrt(),
                    low_observation_rms=ol.detach().float().square().mean().sqrt(),
                    high_observation_rms=oh.detach().float().square().mean().sqrt(),
                    core_output_rms=result.detach().float().square().mean().sqrt())
        return result

    def forward_with_context(self, low, high, *, image, restoration):
        del image
        return self(restoration, low, high)
