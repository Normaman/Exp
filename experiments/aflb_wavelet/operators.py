"""Signed Haar coordinates and conditional local aggregation, no RGB heads.

Kernel response mixing follows the KBA idea (https://arxiv.org/abs/2303.02881),
but uses native grouped convolutions, shared directional bases and bounded
SIGNED coefficients. This is not KBBlock_s, HINT, HOGformer or StarIR code.
No external gradient condition, multiplicative cross-band term or cache is
included in version1; those require separate evidence and ablations.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from net.model_original import Attention, LayerNorm


def analysis(x, basis="haar"):
    """Return [B,C,h,w] approximation and [B,3,C,h,w] signed details.

    LH=a-b+c-d (column difference), HL=a+b-c-d (row difference),
    HH=a-b-c+d. Pixel packing is an equal-shape, non-frequency control.
    Replicate odd edges and crop them after synthesis. No abs() is applied.
    """
    if basis not in {"haar", "packed"} or x.ndim != 4:
        raise ValueError("Expected BCHW and haar/packed basis")
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")
        a, b, c, d = F.pixel_unshuffle(x, 2).reshape(
            x.shape[0], x.shape[1], 4, x.shape[-2] // 2, x.shape[-1] // 2).unbind(2)
        values = ((a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d)
                  if basis == "haar" else (a, b, c, d))
        scale = 2 if basis == "haar" else 1
        low = values[0] / scale
        high = torch.stack(values[1:], 1) / scale
    return low, high


def synthesis(low, high, size, basis="haar"):
    if basis not in {"haar", "packed"} or high.shape != (low.shape[0], 3, *low.shape[1:]):
        raise ValueError("Mismatched low/detail coordinates")
    if tuple((n + 1) // 2 for n in size) != tuple(low.shape[-2:]):
        raise ValueError("Synthesis size does not match coefficients")
    with torch.autocast(device_type=low.device.type, enabled=False):
        low, high = low.float(), high.float()
        h1, h2, h3 = high.unbind(1)
        values = ((low+h1+h2+h3, low-h1+h2-h3, low+h1-h2-h3, low-h1-h2+h3)
                  if basis == "haar" else (low, h1, h2, h3))
        packed = torch.stack(values, 2).flatten(1, 2) / (2 if basis == "haar" else 1)
        return F.pixel_shuffle(packed, 2)[..., :size[0], :size[1]]


class SharedKernelBases(nn.Module):
    """Mix linear grouped-kernel RESPONSES; no full-resolution unfold tensor."""

    def __init__(self, dim, bases=8, groups=4):
        super().__init__()
        if dim % groups or bases < 1:
            raise ValueError("Channels must divide into groups; bases must be positive")
        self.dim, self.bases, self.groups = dim, bases, groups
        per_group = dim // groups
        self.weight = nn.Parameter(torch.empty(groups, bases, per_group, per_group, 3, 3))
        self.bias = nn.Parameter(torch.zeros(groups, bases, per_group))
        nn.init.kaiming_uniform_(self.weight.flatten(0, 2), a=math.sqrt(5))

    def forward(self, x, coefficients):
        b, c, h, w = x.shape
        if c != self.dim or coefficients.shape != (b, self.bases, h, w):
            raise ValueError("Kernel coefficient shape mismatch")
        responses = F.conv2d(x, self.weight.flatten(0, 2), self.bias.flatten(),
                             padding=1, groups=self.groups)
        responses = responses.reshape(b, self.groups, self.bases, c // self.groups, h, w)
        return torch.einsum("bgmchw,bmhw->bgchw", responses,
                            coefficients.to(responses.dtype)).flatten(1, 2)


def local_operator(dim):
    return nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, groups=dim), nn.GELU(),
                         nn.Conv2d(dim, dim, 1))


class IdentityAFLB(nn.Module):
    def __init__(self):
        super().__init__()
        self.latest_frequency_stats = {}
        self.intervention = "normal"

    def forward(self, image, features):
        return features


class WaveletAFLB(nn.Module):
    def __init__(self, channels, mode, heads=4, width=None, bases=8):
        super().__init__()
        if mode not in {"packed_conv", "wavelet_conv", "independent", "joint"}:
            raise ValueError(mode)
        self.mode = mode
        self.basis = "packed" if mode == "packed_conv" else "haar"
        self.dim = width or max(8, min(48, channels // 4))
        if self.dim % 4:
            raise ValueError("Width must be divisible by four")
        self.norm = LayerNorm(channels, "WithBias")
        self.input = nn.Conv2d(channels, self.dim, 1)
        self.low_norm = LayerNorm(self.dim, "WithBias")
        self.dynamic = mode in {"independent", "joint"}
        self.low_operator = (Attention(self.dim, math.gcd(self.dim, heads), False)
                             if self.dynamic else local_operator(self.dim))
        if self.dynamic:
            self.direction = nn.Parameter(torch.randn(3, 4) * .02)
            self.high_project = nn.Conv2d(self.dim, self.dim, 1)
            self.coefficients = nn.Sequential(
                nn.Conv2d(2 * self.dim + 4, self.dim, 1), nn.GELU(),
                nn.Conv2d(self.dim, self.dim, 3, padding=1, groups=self.dim), nn.GELU(),
                nn.Conv2d(self.dim, bases, 1))
            self.aggregate = SharedKernelBases(self.dim, bases)
        else:
            self.high_operator = local_operator(self.dim)
        # Same feedback parameter shapes for independent and joint. The
        # independent control sees ONLY low-band quantities in this path.
        self.feedback = nn.Sequential(nn.Conv2d(4 * self.dim, self.dim, 1), nn.GELU(),
                                      nn.Conv2d(self.dim, self.dim, 3, padding=1, groups=self.dim))
        self.output = nn.Conv2d(self.dim, channels, 1)
        self.gain = nn.Parameter(torch.full((1, channels, 1, 1), .1))
        # A SINGLE zero factor. New arms start as identity at the replaced
        # scale, NOT as the trained original AFLB. Do not zero gain as well.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.latest_frequency_stats = {}
        self.intervention = "normal"

    def subband_updates(self, low, high, intervention="normal"):
        """Feature corrections, not ground-truth degradation or image residuals."""
        if intervention not in {"normal", "shift_low", "zero_feedback"}:
            raise ValueError(intervention)
        b, _, c, h, w = high.shape
        delta_low = self.low_operator(self.low_norm(low))
        low_state = low + delta_low
        flat_high = high.reshape(b * 3, c, h, w)
        if self.dynamic:
            if self.mode == "joint":
                context = low_state
                if intervention == "shift_low":
                    context = torch.roll(context, (h // 2, w // 2), (-2, -1))
                context = context[:, None].expand(-1, 3, -1, -1, -1).reshape(b * 3, c, h, w)
            else:
                # All coefficients remain trainable; no cross-band content.
                context = flat_high
            direction = self.direction[None, :, :, None, None].expand(b, -1, -1, h, w)
            logits = self.coefficients(torch.cat((context, flat_high, direction.reshape(b * 3, 4, h, w)), 1))
            # Bounded, signed offsets around equal mixing, NOT probabilities.
            coefficients = 1 / self.aggregate.bases + .25 * logits.float().tanh()
            updated_high = self.aggregate(self.high_project(flat_high), coefficients)
        else:
            coefficients = None
            updated_high = self.high_operator(flat_high)
        delta_high = updated_high.reshape(b, 3, c, h, w)
        feedback_source = (delta_high if self.mode == "joint" else
                           delta_low[:, None].expand(-1, 3, -1, -1, -1))
        if intervention == "zero_feedback" and self.mode == "joint":
            # Preserve the low-state input; remove only detail-to-low evidence.
            feedback_source = feedback_source * 0
        feedback = self.feedback(torch.cat((low_state, feedback_source.flatten(1, 2)), 1))
        return delta_low + feedback, delta_high, coefficients

    def forward(self, image, features, intervention=None):
        # Kept for interface compatibility only; no input-image FFT, RGB
        # correction head or gradient descriptor enters this feature block.
        intervention = self.intervention if intervention is None else intervention
        if intervention == "zero_update":
            return features
        low, high = analysis(self.input(self.norm(features)), self.basis)
        delta_low, delta_high, coefficients = self.subband_updates(low, high, intervention)
        delta = self.output(synthesis(delta_low, delta_high, features.shape[-2:], self.basis))
        with torch.no_grad():
            self.latest_frequency_stats = {
                "wavelet_update_rms": delta.float().square().mean().sqrt().detach(),
                "wavelet_low_delta_rms": delta_low.float().square().mean().sqrt().detach(),
                "wavelet_high_delta_rms": delta_high.float().square().mean().sqrt().detach(),
            }
            if coefficients is not None:
                self.latest_frequency_stats["wavelet_coefficient_std"] = coefficients.std(unbiased=False).detach()
        return features + (self.gain * delta).to(features.dtype)
