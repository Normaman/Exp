"""Adaptations, NOT reproductions or guaranteed structure preservation.

References: github.com/zxqing01/MPSA (ACE) and
github.com/oucailab/SUCode/blob/main/basicsr/archs/my_sucode_arch.py (FreqFuseBlock).
Use channel LayerNorm instead of BN, depthwise stripes, and positive spectral
gains. No modules here identify clean structure, rain, or noise explicitly.
Only FFT and attention reductions need FP32; no per-pixel Python loops.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from net.model_original import LayerNorm


class AxialStructureAttention(nn.Module):
    """Replace one attention sublayer; caller retains residual, norms and FFN."""
    def __init__(self, channels, heads=1):
        super().__init__()
        if channels % heads:
            raise ValueError("Heads must divide channels")
        self.dim, self.num_heads = channels, heads
        self.audit_mode = "native"
        self.qkv = nn.Conv2d(channels, 3*channels, 1, bias=False)
        self.qkv_dwconv = nn.Conv2d(3*channels, 3*channels, 3, padding=1, groups=3*channels, bias=False)
        self.stripe_h = nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), groups=channels)
        self.stripe_v = nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels)
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.context = nn.Conv2d(channels, channels, 1)
        self.project_out = nn.Conv2d(channels, channels, 1, bias=False)

    def transfer(self, previous):
        # A useful projection initialization, NOT an equivalent attention.
        with torch.no_grad():
            if hasattr(previous, "qkv"):
                self.qkv.weight.copy_(previous.qkv.weight)
                self.qkv_dwconv.weight.copy_(previous.qkv_dwconv.weight)
            else:
                for target, source in ((self.qkv, previous.to_hidden), (self.qkv_dwconv, previous.to_hidden_dw)):
                    q, v = source.weight.chunk(2, 0)
                    target.weight.copy_(torch.cat((q, q, v), 0))
            self.project_out.weight.copy_(previous.project_out.weight)

    def _axis(self, q, k, v, collapse):
        b, c = q.shape[:2]
        def tokens(x):
            return x.mean(collapse).reshape(b, self.num_heads, c//self.num_heads, -1).transpose(-1, -2)
        qt, kt, vt = (tokens(x) for x in (q, k, v))
        with torch.autocast(device_type=q.device.type, enabled=False):
            weights = (qt.float() @ kt.float().transpose(-1, -2) / math.sqrt(c//self.num_heads)).softmax(-1)
            out = weights @ vt.float()
        return out.transpose(-1, -2).reshape(b, c, -1).to(v.dtype)

    def forward(self, x):
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, 1)
        local = F.gelu(self.local(v) + self.stripe_h(v) + self.stripe_v(v))
        if self.audit_mode == "no_axial_context":
            gate = torch.ones_like(local)
        else:
            row = self._axis(q, k, v, -1).unsqueeze(-1)
            column = self._axis(q, k, v, -2).unsqueeze(-2)
            gate = self.context(v + row + column).sigmoid()
        return self.project_out(local * gate)


class LocalSpectralRefine(nn.Module):
    """Replace FreRefine, conditioned on low/high AND current decoder feature.

Unlike FAFF's unconstrained magnitude prediction, multiply the complex
coefficients by strictly positive gains; no angle extraction or phase learning.
This does not guarantee RGB structure preservation. Final local scale/shift
maps are B*C*H*W, not global pooled channel gates.
"""
    def __init__(self, channels):
        super().__init__()
        self.audit_mode = "native"
        self.in_conv = nn.Conv2d(3*channels, channels, 1)
        self.norm = LayerNorm(channels, "WithBias")
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        hidden = max(channels//2, 8)
        self.spectral_gain = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, channels, 1))
        nn.init.zeros_(self.spectral_gain[-1].weight)
        nn.init.zeros_(self.spectral_gain[-1].bias)
        self.affine = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                                    nn.GELU(), nn.Conv2d(channels, 2*channels, 1))
        nn.init.normal_(self.affine[-1].weight, std=.001)
        nn.init.zeros_(self.affine[-1].bias)
        # Keep this pretrained projection at its original key.
        self.proj = nn.Conv2d(channels, channels, 1)

    def frequency_correction(self, feature):
        with torch.autocast(device_type=feature.device.type, enabled=False):
            spectrum = torch.fft.rfft2(feature.float(), norm="ortho")
        # 1x1 channel mixing at each coefficient. Nonnegative real gains keep
        # conjugate symmetry on the rFFT boundary; arbitrary frequency-space
        # 3x3 convolution would not necessarily preserve it.
        logits = self.spectral_gain(torch.log1p(spectrum.abs()))
        with torch.autocast(device_type=feature.device.type, enabled=False):
            gain = torch.exp(.5 * logits.float().tanh())
            delta = torch.fft.irfft2(spectrum * (gain-1), s=feature.shape[-2:], norm="ortho")
        return delta.to(feature.dtype)

    def forward(self, low, high, current):
        z = self.norm(self.in_conv(torch.cat((low, high, current), 1)))
        correction = (torch.zeros_like(z) if self.audit_mode == "no_spectral" else self.frequency_correction(z))
        condition = z + F.gelu(self.local(z)) + z * correction
        scale, shift = self.affine(condition).chunk(2, 1)
        if self.audit_mode == "mean_affine":
            scale, shift = (t.mean((-2, -1), keepdim=True) for t in (scale, shift))
        elif self.audit_mode == "shuffle_affine":
            offsets = (max(1, z.shape[-2]//2), max(1, z.shape[-1]//3))
            scale, shift = (t.roll(offsets, (-2, -1)) for t in (scale, shift))
        return self.proj((low+high) * (1 + .5*scale.tanh()) + shift)
