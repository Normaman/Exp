"""AFEM-style local KERNEL-spectrum modulation, not image-band separation.

The dynamic arm averages the SAME two gains; capacity and initialization are
identical. Both perform signed, per-position, channel-shared 7x7 aggregation.
No rain mask, confidence estimate, experts, zero output branch, or old Fre CA.
"""
import torch
from torch import nn
from experiments.bottleneck_afem.operators import IdentityAdaptiveFrequency
from experiments.adaptive_kernel.operators import apply_local_kernels

ARMS=('dynamic','spectral')
AUDITS=('native','flat_groups','mean_kernel','shuffle_kernel','identity_kernel','bypass_fre')


class KernelRecovery(IdentityAdaptiveFrequency):
    def __init__(self,channels,arm,kernel_size=7,row_chunk=8):
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(channels,kernel_size,row_chunk)
        self.arm=arm
        self.audit_mode='native'
        self.neutral_gains=False
        self.collect_diagnostics=False
        self.latest_stats={}

    def correction_kernels(self,feature):
        k=self.kernel_size;b,_,h,w=feature.shape
        with torch.autocast(device_type=feature.device.type,enabled=False):
            condition=self.norm(feature.float())
            residual=self.kernel_generator(condition).permute(0,2,3,1).reshape(b,h,w,k,k)
            delta=2*self.gain_generator(condition).sigmoid().permute(0,2,3,1)-1
            if self.neutral_gains:delta=delta*0
            if self.arm=='dynamic' or self.audit_mode=='flat_groups':
                delta=delta.mean(-1,keepdim=True).expand_as(delta)
            response=torch.einsum('bhwn,nij->bhwij',delta,self.group_masks)
            kernels=torch.fft.irfft2(
                torch.fft.rfft2(residual,norm='ortho')+
                torch.fft.rfft2(self.identity_kernel+residual,norm='ortho')*response,
                s=(k,k),norm='ortho')
            if self.collect_diagnostics:
                self.latest_stats=dict(
                    gain_mean=(delta+1).detach().mean(),
                    gain_spatial_std=delta.detach().std((1,2),unbiased=False).mean(),
                    gain_group_difference=(delta[...,0]-delta[...,1]).detach().abs().mean(),
                    correction_kernel_rms=kernels.detach().square().mean().sqrt(),
                    kernel_spatial_std=kernels.detach().std((1,2),unbiased=False).mean())
            if self.audit_mode=='mean_kernel':
                kernels=kernels.mean((1,2),keepdim=True).expand_as(kernels)
            elif self.audit_mode=='shuffle_kernel':
                kernels=kernels.roll((max(1,h//2),max(1,w//3)),(1,2))
            elif self.audit_mode=='identity_kernel':kernels=kernels*0
            return kernels

    def forward(self,feature):
        return feature+apply_local_kernels(feature,self.correction_kernels(feature),
            self.row_chunk,recompute=torch.is_grad_enabled())


class RecoveryFre(nn.Module):
    """Replace ENTIRE Fre body, retaining only its trained two output scales.

Identity internal kernels do NOT imply equivalence to the pretrained Fre.
The RGB argument is deliberately unused: blind restoration can use current
features without an extra direct RGB guide. Value/readout mix channels.
"""
    def __init__(self,previous,arm):
        super().__init__()
        channels=previous.para1.numel()
        self.para1=nn.Parameter(previous.para1.detach().clone())
        self.para2=nn.Parameter(previous.para2.detach().clone())
        self.value=nn.Conv2d(channels,channels,1)
        self.core=KernelRecovery(channels,arm)
        self.readout=nn.Conv2d(channels,channels,1)
        for layer in (self.value,self.readout):
            nn.init.dirac_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,image,current):
        if self.core.audit_mode=='bypass_fre':return current
        payload=self.readout(self.core(self.value(current)))
        if self.core.collect_diagnostics:
            self.core.latest_stats['payload_rms']=payload.detach().float().square().mean().sqrt()
        return self.para1*payload+self.para2*current
