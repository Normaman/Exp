"""Attend to native coarse-grid neighbours without interpolating their features."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from experiments.multiscale_encoder.operators import ContextEncoder, ScaleFusion, mixer


class NativeGridAttention(nn.Module):
    """Four fine queries per parent cell attend to its valid 3x3 coarse neighbourhood.

    Matching uses normalized Q/K; V retains context amplitude. This is local
    spatial attention between two resolutions, not AdaIR channel attention.
    """
    def __init__(self, channels, same_channels, coarse_channels):
        super().__init__()
        self.heads = math.gcd(channels, 4)
        self.key_dim = 8
        self.query = nn.Conv2d(channels+same_channels, self.heads*self.key_dim, 1, bias=False)
        self.key = nn.Conv2d(coarse_channels, self.heads*self.key_dim, 1, bias=False)
        self.value = nn.Conv2d(coarse_channels, channels, 1, bias=False)
        self.log_temperature = nn.Parameter(torch.full((self.heads,1,1,1,1), math.log(2.)))
        offsets = torch.stack(torch.meshgrid(torch.arange(-1,2), torch.arange(-1,2), indexing='ij'), -1).reshape(9,2)
        fine_offsets = torch.tensor([[-.25,-.25],[-.25,.25],[.25,-.25],[.25,.25]])
        geometric = -(fine_offsets[:,None]-offsets[None]).square().sum(-1)/(2*.7**2)
        self.relative_bias = nn.Parameter(geometric.expand(self.heads,-1,-1).clone())
        self.capture = False
        self.entropy = None

    def forward(self, detail, same, coarse, uniform=False):
        batch, channels, height, width = detail.shape
        ch, cw = coarse.shape[-2:]
        if (height,width)!=(2*ch,2*cw) or same.shape[-2:]!=(height,width):
            raise ValueError('Native-grid attention requires adjacent2x scales and aligned same-scale context')
        heads, kd, vd = self.heads, self.key_dim, channels//self.heads
        q = self.query(torch.cat((detail,same),1))
        q = q.reshape(batch,heads,kd,ch,2,cw,2).permute(0,1,3,5,4,6,2).reshape(batch,heads,ch,cw,4,kd)
        def neighbourhood(value,dim):
            return F.unfold(value,3,padding=1).reshape(batch,heads,dim,9,ch,cw).permute(0,1,4,5,3,2)
        k = neighbourhood(self.key(coarse),kd)
        v = neighbourhood(self.value(coarse),vd)
        valid = F.unfold(coarse.new_ones(1,1,ch,cw),3,padding=1)
        valid = valid.reshape(1,1,9,ch,cw).permute(0,1,3,4,2).unsqueeze(-2).bool()
        with torch.autocast(device_type=detail.device.type,enabled=False):
            if uniform:
                logits = torch.zeros((batch,heads,ch,cw,4,9),device=detail.device,dtype=torch.float32)
            else:
                logits = F.normalize(q.float(),dim=-1) @ F.normalize(k.float(),dim=-1).transpose(-1,-2)
                logits = logits*self.log_temperature.float().exp().clamp(.1,20.)
                logits = logits+self.relative_bias.float()[None,:,None,None]
            weights = logits.masked_fill(~valid,float('-inf')).softmax(-1)
            if self.capture:
                self.entropy = -(weights.detach()*weights.detach().clamp_min(1e-12).log()).sum(-1).mean()
        # Avoid expanding the entire coarse map to fine resolution before selection.
        aggregate = weights.to(v.dtype) @ v
        return aggregate.reshape(batch,heads,ch,cw,2,2,vd).permute(0,1,6,2,4,3,5).reshape(batch,channels,height,width)


class CrossScaleFusion(nn.Module):
    """Native-grid context selection controls aggregation of fine-grid detail values."""
    def __init__(self,channels,context_channels,coarse_channels):
        super().__init__()
        self.channels = channels
        self.groups = math.gcd(channels,8)
        self.same_project = nn.Conv2d(context_channels,channels,1)
        self.cross_attention = NativeGridAttention(channels,context_channels,coarse_channels)
        self.value = nn.Conv2d(channels,channels,1,bias=False)
        self.local = mixer(2*channels,max(8,channels//2),9*self.groups)
        self.output = nn.Conv2d(channels,channels,1,bias=False)
        nn.init.zeros_(self.output.weight)
        self.audit_mode = 'native'
        self.capture = False
        self.cache = None

    def forward(self,detail,context,coarse):
        if self.audit_mode=='bypass':return detail
        same = self.same_project(context)
        self.cross_attention.capture = self.capture
        self.cross_attention.entropy = None
        try:
            if self.audit_mode=='same_scale':
                condition = same
            else:
                if self.audit_mode=='shuffle':
                    coarse = torch.roll(coarse,(max(1,coarse.shape[-2]//2),max(1,coarse.shape[-1]//2)),(-2,-1))
                condition = same+self.cross_attention(detail,context,coarse,uniform=self.audit_mode=='uniform')
            batch,channels,height,width = detail.shape
            value = self.value(detail)
            patches = F.unfold(F.pad(value,(1,1,1,1),mode='replicate'),3)
            patches = patches.reshape(batch,self.groups,channels//self.groups,9,height,width)
            logits = self.local(torch.cat((detail,condition),1))
            weights = logits.reshape(batch,self.groups,9,height,width).float().softmax(2).to(value.dtype)
            aggregate = (patches*weights[:,:,None]).sum(3).reshape_as(value)
            correction = self.output(aggregate-value)
            if self.capture:
                rms = lambda x:x.detach().float().square().mean().sqrt()
                self.cache = dict(correction_rms=rms(correction),relative_change=rms(correction)/rms(detail).clamp_min(1e-8))
                if self.cross_attention.entropy is not None:
                    self.cache['cross_attention_entropy'] = self.cross_attention.entropy
            return detail+correction
        finally:
            self.cross_attention.capture = False
            self.cross_attention.entropy = None


def make_fusion(channels,context_channels,coarse_channels,arm):
    if arm=='cross':return CrossScaleFusion(channels,context_channels,coarse_channels)
    if arm=='resize':return ScaleFusion(channels,context_channels,coarse_channels,'conditioned')
    if arm!='conv':raise ValueError(arm)
    # Ordinary resize+concat+conv control, capacity matched to the complete cross layer.
    with torch.random.fork_rng(devices=[]):
        target = sum(p.numel() for p in CrossScaleFusion(channels,context_channels,coarse_channels).parameters())
    layer = ScaleFusion(channels,context_channels,coarse_channels,'conv')
    fixed = sum(p.numel() for p in layer.parameters())-sum(p.numel() for p in layer.local.parameters())
    width = min(range(1,8*channels+1),key=lambda h:abs(fixed+(3*channels+11)*h+channels-target))
    layer.local = mixer(2*channels,width,channels)
    return layer
