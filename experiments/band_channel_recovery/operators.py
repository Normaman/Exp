"""Regional joint subband/CHANNEL attention, not band/spatial-token attention.

Haar supplies signed feature coordinates (MWCNN); transposed attention follows
Restormer's operation, but estimates a joint band/channel matrix per region.
Neither paper supplies this complete block; this is a testable adaptation.
All payload values pass attention. There is no trainable bypass, tiny exchange
readout, FFT split, original FreRefine, or original terminal cross-attention.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.local_band_transfer_v2.operators import haar_analysis, haar_synthesis

ARMS = ('intra', 'joint')
AUDITS = ('native', 'no_cross', 'identity_attention', 'uniform_attention',
          'shuffle_attention', 'no_condition', 'shuffle_condition', 'off')


class RegionalBandChannel(nn.Module):
    def __init__(self, channels, arm='joint', heads=8, window=8):
        super().__init__()
        if arm not in ARMS or channels % heads or window < 2:
            raise ValueError('Valid arm, channels divisible by heads, window>=2 required')
        self.channels, self.arm, self.heads, self.window = channels, arm, heads, window
        self.value_width = channels
        context = max(4, channels // 16)
        self.norm = nn.LayerNorm(channels)
        self.observation = nn.Sequential(nn.Conv2d(3, context, 3, padding=1), nn.GELU())
        self.matching = nn.Sequential(nn.Conv2d(channels+context, 2*channels, 1, bias=False),
            nn.Conv2d(2*channels, 2*channels, 3, padding=1, groups=2*channels, bias=False))
        self.values = nn.ModuleList(nn.Sequential(nn.Conv2d(channels, channels, 1, bias=True),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)) for _ in range(4))
        self.readouts = nn.ModuleList(nn.Conv2d(channels, channels, 1, bias=True) for _ in range(4))
        self.log_temperature = nn.Parameter(torch.full((heads, 1, 1), math.log(2.)))
        # A NONZERO main payload and near-diagonal relation, not two zero gates.
        # Initial output is NOT the pretrained Fre; bounded fitting is measured.
        self.diagonal_bias = nn.Parameter(torch.full((heads, 1, 1), math.log(max(2, 4*channels//heads-1))))
        with torch.no_grad():
            for path, output in zip(self.values, self.readouts):
                nn.init.eye_(path[0].weight[:, :, 0, 0]); path[0].bias.zero_()
                path[1].weight.zero_(); path[1].weight[:, 0, 1, 1] = 1
                nn.init.eye_(output.weight[:, :, 0, 0]); output.bias.zero_()
        self.audit, self.latest_stats = 'native', {}

    def partition(self, x):
        # B,4,C,H,W -> B,regions,heads,(4*C/head),window_area.
        b, bands, c, h, w = x.shape
        n = self.window
        ph, pw = (h+n-1)//n*n, (w+n-1)//n*n
        x = F.pad(x, (0, pw-w, 0, ph-h))
        x = x.reshape(b, bands, self.heads, c//self.heads, ph//n, n, pw//n, n)
        x = x.permute(0, 4, 6, 2, 1, 3, 5, 7).reshape(b, -1, self.heads, 4*c//self.heads, n*n)
        return x, (h, w, ph, pw)

    def unpartition(self, x, shape):
        h, w, ph, pw = shape
        b, _, _, _, _ = x.shape
        n, c = self.window, self.channels
        x = x.reshape(b, ph//n, pw//n, self.heads, 4, c//self.heads, n, n)
        x = x.permute(0, 4, 3, 5, 1, 6, 2, 7).reshape(b, 4, c, ph, pw)
        return x[..., :h, :w]

    def aggregate(self, q, k, v):
        qt, shape = self.partition(q)
        kt, _ = self.partition(k)
        vt, _ = self.partition(v)
        d = qt.shape[-2]
        bands = torch.arange(4, device=q.device).repeat_interleave(self.channels//self.heads)
        same_band = bands[:, None] == bands[None, :]
        eye = torch.eye(d, device=q.device, dtype=torch.bool)
        with torch.autocast(device_type=q.device.type, enabled=False):
            # Padding contributes zero to the spatial signatures and V. No
            # averaging of padded pixels and no mixing between batch images.
            logits = F.normalize(qt.float(), dim=-1) @ F.normalize(kt.float(), dim=-1).transpose(-2, -1)
            logits = logits*self.log_temperature.float().clamp(-4, 4).exp()[None, None]
            logits = logits + self.diagonal_bias.float()[None, None]*eye
            allowed = same_band if self.arm == 'intra' or self.audit == 'no_cross' else torch.ones_like(eye)
            if self.audit == 'uniform_attention':
                logits = logits*0
            attention = logits.masked_fill(~allowed, -torch.inf).softmax(-1)
            if self.audit == 'identity_attention':
                attention = eye.float().expand_as(attention)
            elif self.audit == 'shuffle_attention':
                attention = attention.roll(max(1, attention.shape[1]//2), 1)
            recovered = attention @ vt.float()
            stats = dict(cross_band_mass=(attention*(~same_band)).sum(-1).mean().detach(),
                diagonal_mass=attention.diagonal(dim1=-2, dim2=-1).mean().detach(),
                attention_entropy=-(attention*attention.clamp_min(1e-12).log()).sum(-1).mean().detach(),
                relation_spatial_std=attention.std(1, unbiased=False).mean().detach())
        return self.unpartition(recovered, shape).to(v.dtype), stats

    def forward(self, image, current):
        if self.audit not in AUDITS or image.ndim != 4 or image.shape[1] != 3 or image.shape[0] != current.shape[0]:
            raise ValueError('Paired degraded RGB image and valid intervention required')
        bands, size = haar_analysis(current.float())
        z = torch.stack(bands, 1)
        b, _, c, h, w = z.shape
        observed = F.interpolate(image.float(), size, mode='bilinear', align_corners=False, antialias=True)
        observed_bands, _ = haar_analysis(observed)
        condition = self.observation(torch.stack(observed_bands, 1).reshape(b*4, 3, h, w))
        condition = condition.reshape(b, 4, -1, h, w)
        if self.audit == 'no_condition':
            condition = condition*0
        elif self.audit == 'shuffle_condition':
            condition = condition.roll((max(1,h//2),max(1,w//3)), (-2,-1))
        descriptor = self.norm(z.permute(0,1,3,4,2)).permute(0,1,4,2,3)
        match = self.matching(torch.cat((descriptor,condition),2).reshape(b*4,-1,h,w))
        q, k = match.reshape(b,4,2*c,h,w).chunk(2,2)
        values = torch.stack([layer(z[:,i]) for i,layer in enumerate(self.values)],1)
        recovered, stats = self.aggregate(q,k,values)
        coefficients = torch.stack([layer(recovered[:,i]) for i,layer in enumerate(self.readouts)],1)
        payload = haar_synthesis(tuple(coefficients.float().unbind(1)),size).to(current.dtype)
        if self.audit == 'off':
            payload = payload*0
        self.latest_stats = dict(stats,payload_rms=payload.detach().float().square().mean().sqrt())
        return payload


class RecoveryFre(nn.Module):
    def __init__(self, old, arm='joint'):
        super().__init__()
        self.para1 = nn.Parameter(old.para1.detach().clone())
        self.para2 = nn.Parameter(old.para2.detach().clone())
        channels = old.para1.numel()
        self.core = RegionalBandChannel(channels, arm, heads=math.gcd(8,channels))

    def forward(self, image, current):
        payload = self.core(image,current)
        update, skip = self.para1*payload, self.para2*current
        rms = lambda x:x.detach().float().square().mean().sqrt()
        self.core.latest_stats.update(effective_update_rms=rms(update),skip_writeback_rms=rms(skip))
        return skip+update
