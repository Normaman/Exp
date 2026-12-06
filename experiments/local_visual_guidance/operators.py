"""Redistribute an existing AFEM kernel's neighbours using a local visual map.

The map estimates input/GT correction magnitude, NOT semantic structure
reliability. No CLIP, new image branch, expert, FFT split or Fre replacement.
This is a diagnostic prototype, not the MGN-AIR architecture or a novelty claim.
"""
import math
import torch
from torch import nn

from experiments.bottleneck_afem.operators import IdentityAdaptiveFrequency

ARMS=('unsupervised','supervised')
AUDITS=('native','identity_condition','image_mean','shuffle_condition')


def redistribute(kernels, demand):
    """BHWKK signed correction kernels; preserve each original kernel sum.

    Demand=.5 is EXACTLY the original kernel. At larger demand, outer offsets
    receive a larger multiplier; center compensation preserves the DC response.
    This changes neighbour allocation, not merely an output residual scalar.
    It does NOT guarantee restoration/sharpening or protect semantic structure.
    """
    if kernels.ndim!=5 or demand.shape!=(kernels.shape[0],1,*kernels.shape[1:3]):
        raise ValueError('Expected BHWKK kernels and aligned B1HW demand')
    k=kernels.shape[-1]
    if kernels.shape[-2]!=k or k<3 or k%2!=1:
        raise ValueError('Odd square kernel >=3 required')
    with torch.autocast(device_type=kernels.device.type,enabled=False):
        axis=torch.arange(k,device=kernels.device,dtype=torch.float32)-k//2
        radius=(axis[:,None].square()+axis[None,:].square())
        radius=radius/radius.max()
        # Bounded gain .5..2 for demand0..1. No learnable zero strength.
        multiplier=torch.exp(math.log(2.)*(2*demand.float().permute(0,2,3,1)-1)[...,None]*radius)
        change=kernels.float()*(multiplier-1)
        center=torch.zeros_like(radius);center[k//2,k//2]=1
        change=change-change.sum((-2,-1),keepdim=True)*center
        return kernels.float()+change


class DemandAFEM(IdentityAdaptiveFrequency):
    def __init__(self,channels,kernel_size=7,row_chunk=16):
        super().__init__(channels,kernel_size,row_chunk)
        width=max(8,min(32,channels//4))
        self.demand_head=nn.Sequential(nn.Conv2d(channels,width,1),nn.GELU(),
            nn.Conv2d(width,width,3,padding=1,groups=width),nn.GELU(),nn.Conv2d(width,1,1))
        nn.init.zeros_(self.demand_head[-1].weight);nn.init.zeros_(self.demand_head[-1].bias)
        self.demand_audit='native'
        self.last_logits=None
        self.latest_demand_stats={}

    def correction_kernels(self,feature):
        original=super().correction_kernels(feature)
        # Auxiliary gradients update ONLY this new head. Detach AFTER the
        # existing norm, so even the inherited norm receives no map-loss grad.
        descriptor=self.norm(feature.float()).detach()
        with torch.autocast(device_type=feature.device.type,enabled=False):
            logits=self.demand_head(descriptor.float())
            self.last_logits=logits
            demand=logits.sigmoid()
            if self.demand_audit=='identity_condition':
                used=demand*0+.5
            elif self.demand_audit=='image_mean':
                used=demand.mean((-2,-1),keepdim=True).expand_as(demand)
            elif self.demand_audit=='shuffle_condition':
                used=demand.roll((max(1,demand.shape[-2]//2),max(1,demand.shape[-1]//3)),(-2,-1))
            elif self.demand_audit=='native':
                used=demand
            else:
                raise ValueError(self.demand_audit)
            kernels=redistribute(original,used)
            with torch.no_grad():
                rms=lambda value:value.float().square().mean().sqrt()
                self.latest_demand_stats=dict(demand_mean=demand.mean(),
                    demand_spatial_std=demand.std((-2,-1),unbiased=False).mean(),
                    demand_used_difference=(used-demand).abs().mean(),
                    kernel_change_rms=rms(kernels-original),
                    kernel_relative_change=rms(kernels-original)/rms(original).clamp_min(1e-8),
                    dc_preservation_error=(kernels.sum((-2,-1))-original.sum((-2,-1))).abs().max())
        return kernels
