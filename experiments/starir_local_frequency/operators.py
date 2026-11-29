"""Overlapping orthonormal DCT and image-valued correction proposals.

The oracle is a coefficient-space training target, NOT a guarantee of final
RGB improvement. No feature channel is treated as a clean image coefficient.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class WindowDCT(nn.Module):
    def __init__(self, window=8):
        super().__init__()
        if window < 4 or window % 2:
            raise ValueError('Use an even window >=4')
        self.window, self.stride = window, window // 2
        k = torch.arange(window, dtype=torch.float64)[:, None]
        n = torch.arange(window, dtype=torch.float64)[None, :]
        matrix = (math.pi / window * (n + .5) * k).cos() * math.sqrt(2 / window)
        matrix[0] /= math.sqrt(2)
        self.register_buffer('matrix', matrix.float(), persistent=False)

    def padding(self, height, width):
        w, s = self.window, self.stride
        return tuple(max(w, math.ceil(max(v - w, 0) / s) * s + w) for v in (height, width))

    def patches(self, image):
        b, c, h, w = image.shape
        hp, wp = self.padding(h, w)
        image = F.pad(image, (0, wp-w, 0, hp-h), mode='replicate')
        values = F.unfold(image, self.window, stride=self.stride)
        count = values.shape[-1]
        return values.transpose(1, 2).reshape(b*count, c, self.window, self.window), (b,c,h,w,hp,wp,count)

    def analysis(self, image):
        with torch.autocast(device_type=image.device.type,enabled=False):
            patches, shape = self.patches(image.float())
            return self.matrix @ patches @ self.matrix.T, shape

    def synthesis(self, values, shape):
        with torch.autocast(device_type=values.device.type,enabled=False):
            b,c,h,w,hp,wp,count = shape
            patches = self.matrix.T @ values.float() @ self.matrix
            columns = patches.reshape(b, count, c*self.window*self.window).transpose(1,2)
            result = F.fold(columns, (hp,wp), self.window, stride=self.stride)
            ones = torch.ones((1,self.window*self.window,count),device=values.device,dtype=torch.float32)
            weight = F.fold(ones, (hp,wp), self.window, stride=self.stride)
            return (result / weight)[...,:h,:w]


def oracle_step(current, proposal, target, minimum_energy=1e-10):
    """Detached least-squares step in [0,1], RGB channels grouped per frequency."""
    with torch.no_grad():
        energy = proposal.detach().square().sum(1, keepdim=True)
        numerator = (proposal.detach() * (target.detach()-current.detach())).sum(1, keepdim=True)
        valid = energy > minimum_energy
        step = (numerator / energy.clamp_min(minimum_energy)).clamp(0,1)
        return step, valid


class LocalFrequencyCorrection(nn.Module):
    """Three-channel image state provides interpretable training targets.

    This is a new module alongside StarIR blocks, not an implementation of
    AdaIR FreRefine or AdaptIR AFEM. Window-local gates are NOT per-pixel FFTs.
    """
    def __init__(self, channels, mode='contribution', window=8, hidden=12):
        super().__init__()
        if mode not in ('proposal','gated','contribution'):
            raise ValueError(mode)
        self.mode, self.audit_mode = mode, 'native'
        self.transform = WindowDCT(window)
        self.readout = nn.Conv2d(channels,3,1)
        self.condition = nn.Sequential(nn.Conv2d(channels,hidden,1),nn.GELU(),
            nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden))
        # Full spectrum, with spatial-window context and explicit frequency coordinates.
        self.proposal = nn.Sequential(nn.Conv2d(hidden+8,hidden,1),nn.GELU(),
            nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden),nn.GELU(),nn.Conv2d(hidden,3,1))
        self.controller = nn.Sequential(nn.Conv2d(hidden+11,hidden,1),nn.GELU(),nn.Conv2d(hidden,1,1))
        self.feedback = nn.Conv2d(3,channels,1,bias=False)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)
        nn.init.zeros_(self.proposal[-1].weight);nn.init.zeros_(self.proposal[-1].bias)
        nn.init.zeros_(self.controller[-1].weight);nn.init.zeros_(self.controller[-1].bias)
        coords = torch.stack(torch.meshgrid(torch.linspace(0,1,window),torch.linspace(0,1,window),indexing='ij'))
        self.register_buffer('coordinates',coords[None],persistent=False)

    def forward(self, feature, observed, return_aux=False):
        # FFT/DCT, error targets, and inverse synthesis remain FP32 under AMP.
        with torch.autocast(device_type=feature.device.type,enabled=False):
            value = feature.float()
            observed = F.interpolate(observed.float(),feature.shape[-2:],mode='bilinear',align_corners=False)
            current = observed+self.readout(value)
            z, shape = self.transform.analysis(current)
            zx, _ = self.transform.analysis(observed)
            context, _ = self.transform.patches(self.condition(value))
            context = context.mean((-2,-1),keepdim=True).expand(-1,-1,self.transform.window,self.transform.window)
            inputs = torch.cat((z,zx,context,self.coordinates.expand(z.shape[0],-1,-1,-1)),1)
            delta = self.proposal(inputs)
            gate = (torch.ones_like(z[:,:1]) if self.mode=='proposal' else
                    self.controller(torch.cat((inputs,delta),1)).sigmoid())
            if self.audit_mode=='bypass': gate = torch.zeros_like(gate)
            elif self.audit_mode=='uniform': gate = gate.mean((0,2,3),keepdim=True).expand_as(gate)
            elif self.audit_mode=='shuffle': gate = gate.roll(1,0) if gate.shape[0]>1 else gate.flip(-1)
            elif self.audit_mode!='native': raise ValueError(self.audit_mode)
            correction = self.transform.synthesis(gate*delta,shape)
            output = value+self.feedback(correction)
            aux = None
            if return_aux:
                aux = dict(current=current,proposal=current+self.transform.synthesis(delta,shape),
                    accepted=current+correction,z=z,delta=delta,gate=gate,shape=shape,transform=self.transform)
            return output, aux


def auxiliary_loss(records, target, gain_supervision):
    """Same image supervision in all proposal arms; only gain supervision differs."""
    image_losses, step_losses = [], []
    for record in records:
        gt = F.interpolate(target.float(),record['current'].shape[-2:],mode='area')
        image_losses.append(sum(F.l1_loss(record[k],gt) for k in ('current','proposal','accepted'))/3)
        truth, _ = record['transform'].analysis(gt)
        step, valid = oracle_step(record['z'],record['delta'],truth)
        if gain_supervision:
            errors = F.smooth_l1_loss(record['gate'],step,reduction='none')
            step_losses.append((errors*valid).sum()/valid.sum().clamp_min(1))
    image = torch.stack(image_losses).mean()
    gain = torch.stack(step_losses).mean() if step_losses else image*0
    return image, gain
