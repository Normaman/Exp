"""StarIR adaptations (MIT), reference pinned under third_party/starir_reference.

Retain the original multiplication and channel modulation. Window responses
use W=1+delta, unlike decay on the official W parameter. FFT is FP32; only
the correction is cast back under AMP so a zero delta is exactly identity.
"""
import torch
from torch import nn
import torch.nn.functional as F
from net.model_original import LayerNorm, FeedForward


class WindowFilter(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        if mode not in ('star', 'spatial'):
            raise ValueError(mode)
        self.mode = mode
        self.delta = nn.Parameter(torch.zeros(channels, 1, 1, 8, 5) if mode == 'star'
                                  else torch.zeros(channels, 1, 7, 7))

    def forward(self, value, identity=False):
        if identity:
            return value
        b, c, h, w = value.shape
        with torch.autocast(device_type=value.device.type, enabled=False):
            x = value.float()
            if self.mode == 'spatial':
                correction = F.conv2d(x, self.delta.float(), padding=3, groups=c)
            else:
                dh, dw = (-h) % 8, (-w) % 8
                if dw:
                    x = F.pad(x, (0, dw, 0, 0), mode='reflect' if dw < w else 'replicate')
                if dh:
                    x = F.pad(x, (0, 0, 0, dh), mode='reflect' if dh < h else 'replicate')
                rows, cols = x.shape[-2] // 8, x.shape[-1] // 8
                patches = x.reshape(b, c, rows, 8, cols, 8).permute(0, 1, 2, 4, 3, 5).contiguous()
                spectrum = torch.fft.rfft2(patches)
                correction = torch.fft.irfft2(spectrum * self.delta.float(), s=(8, 8))
                correction = correction.permute(0, 1, 2, 4, 3, 5).reshape(b, c, rows*8, cols*8)[:, :, :h, :w]
        return value + correction.to(value.dtype)


class StarAttention(nn.Module):
    """Actual spatial/frequency feature multiplication; no Q/K attention matrix."""
    def __init__(self, dim, bias, mode):
        super().__init__()
        self.dim = dim
        self.to_hidden = nn.Conv2d(dim, 2*dim, 1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(2*dim, 2*dim, 3, padding=1, groups=2*dim, bias=bias)
        self.filter = WindowFilter(dim, mode)
        self.norm = LayerNorm(dim, 'WithBias')
        self.spatial = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, groups=dim), nn.Sigmoid())
        self.plain_channel = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim, dim, 1, bias=bias))
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)
        self.audit_mode = 'native'

    def transfer_mdta(self, state):
        # Q/V projections are compatible subsets; the overall operators are not equivalent.
        with torch.no_grad():
            for target, key in ((self.to_hidden, 'qkv'), (self.to_hidden_dw, 'qkv_dwconv')):
                for suffix in ('weight', 'bias'):
                    parameter = getattr(target, suffix)
                    if parameter is not None:
                        values = state[key+'.'+suffix].chunk(3, 0)
                        parameter.copy_(torch.cat((values[0], values[2]), 0))
            self.project_out.load_state_dict({k.removeprefix('project_out.'): v for k, v in state.items()
                                             if k.startswith('project_out.')}, strict=True)

    def forward(self, x):
        q, v = self.to_hidden_dw(self.to_hidden(x)).chunk(2, 1)
        frequency = self.norm(self.filter(q, self.audit_mode in ('identity_star_filter', 'identity_filters')))
        mixed = v * self.spatial(v) * frequency
        if self.audit_mode != 'no_channel_modulation':
            mixed = self.plain_channel(mixed) * mixed
        return self.project_out(mixed)


class FilterFeedForward(FeedForward):
    def __init__(self, dim, expansion, bias, mode):
        super().__init__(dim, expansion, bias)
        self.filter = WindowFilter(dim, mode)
        self.audit_mode = 'native'

    def forward(self, x):
        return self.filter(super().forward(x), self.audit_mode in ('identity_ffn_filter', 'identity_filters'))


class StarBlock(nn.Module):
    def __init__(self, previous, mode):
        super().__init__()
        dim = previous.attn.qkv.in_channels
        bias = previous.attn.qkv.bias is not None
        self.norm1 = LayerNorm(dim, 'WithBias')
        self.norm2 = LayerNorm(dim, 'WithBias')
        self.attn = StarAttention(dim, bias, mode)
        expansion = (previous.ffn.project_in.out_channels//2) / dim
        self.ffn = FilterFeedForward(dim, expansion, bias, mode)
        self.audit_mode = 'native'
        self.transfer(previous.state_dict())

    def transfer(self, state):
        self.norm1.load_state_dict({k.removeprefix('norm1.'): v for k, v in state.items() if k.startswith('norm1.')})
        self.norm2.load_state_dict({k.removeprefix('norm2.'): v for k, v in state.items() if k.startswith('norm2.')})
        result = self.ffn.load_state_dict({k.removeprefix('ffn.'): v for k, v in state.items() if k.startswith('ffn.')}, strict=False)
        if result.missing_keys != ['filter.delta'] or result.unexpected_keys:
            raise RuntimeError('Unexpected GDFN transfer layout')
        self.attn.transfer_mdta({k.removeprefix('attn.'): v for k, v in state.items() if k.startswith('attn.')})

    def forward(self, x):
        self.attn.audit_mode = self.ffn.audit_mode = self.audit_mode
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))
