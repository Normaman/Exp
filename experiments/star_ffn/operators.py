"""DFFN adaptation of c-yn/StarIR, MIT; see third_party/starir_reference.

The original GDFN weights remain at their pretrained keys. A zero response
increment parameterizes W=1+delta, making initialization exactly identity.
FFT is FP32 and the correction returns to the original GDFN output dtype.
"""
import torch
from torch import nn
import torch.nn.functional as F

from net.model_original import FeedForward


class StarFeedForward(FeedForward):
    def __init__(self, dim, ffn_expansion_factor, bias, mode='dffn', window=8):
        if mode not in ('dffn', 'spatial') or window != 8:
            raise ValueError('This study fixes DFFN window8 and a spatial7 control')
        super().__init__(dim, ffn_expansion_factor, bias)
        self.mode, self.window = mode, window
        self.audit_mode = 'native'
        self.capture = False
        self.cache = None
        if mode == 'dffn':
            self.response_delta = nn.Parameter(torch.zeros(dim, 1, 1, window, window//2+1))
        else:
            self.spatial_delta = nn.Parameter(torch.zeros(dim, 1, 7, 7))

    def spectral_correction(self, value):
        batch, channels, height, width = value.shape
        window = self.window
        pad_h, pad_w = (-height) % window, (-width) % window
        with torch.autocast(device_type=value.device.type, enabled=False):
            x = value.float()
            if pad_w:
                x = F.pad(x, (0, pad_w, 0, 0), mode='reflect' if pad_w < width else 'replicate')
            if pad_h:
                x = F.pad(x, (0, 0, 0, pad_h), mode='reflect' if pad_h < height else 'replicate')
            rows, columns = x.shape[-2]//window, x.shape[-1]//window
            patches = x.reshape(batch, channels, rows, window, columns, window).permute(0,1,2,4,3,5)
            spectrum = torch.fft.rfft2(patches.contiguous(), dim=(-2,-1))
            correction = torch.fft.irfft2(spectrum*self.response_delta.float(),
                                          s=(window,window), dim=(-2,-1))
            correction = correction.permute(0,1,2,4,3,5).reshape(batch,channels,rows*window,columns*window)
            return correction[:, :, :height, :width].to(value.dtype)

    def forward(self, x):
        base = super().forward(x)
        if self.audit_mode == 'bypass':
            return base
        if self.audit_mode != 'native':
            raise ValueError(self.audit_mode)
        correction = (self.spectral_correction(base) if self.mode == 'dffn' else
                      F.conv2d(base, self.spatial_delta, padding=3, groups=base.shape[1]))
        if self.capture:
            self.cache = dict(correction_rms=correction.detach().float().square().mean().sqrt(),
                relative_change=correction.detach().float().norm()/base.detach().float().norm().clamp_min(1e-12))
        return base + correction
