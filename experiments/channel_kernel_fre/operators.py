"""Local value aggregation THEN content-dependent CHANNEL mixing.

Not spatial reference retrieval, a rain/texture classifier or a MoE. All four
channel groups execute. Existing Fre tail projections are reused but wired
differently: Q/K read current S; spatial kernels act on V(S) BEFORE A @ V.
No original RGB FFT bands, FreRefine or old two-input tail-CA call remains.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from net.model_original import LayerNorm
from experiments.adaptive_kernel.operators import apply_local_kernels

ARMS=('local','channel','grouped','grouped_flat')
DEFAULT_ARMS=('local','channel','grouped')
AUDITS=('native','identity_kernel','flat_groups','mean_kernel','shuffle_kernel',
        'tie_groups','no_context','identity_attention','uniform_attention','shuffle_attention','bypass_fre')
GROUPS=4


def shared_field(value):
    """Stable group mean: EXACT first field when all groups are identical."""
    first=value[:,:1]
    return (first+(value-first).mean(1,keepdim=True)).expand_as(value)


class GroupedKernel(nn.Module):
    def __init__(self,channels,arm,kernel_size=7,row_chunk=8):
        super().__init__()
        if arm not in ARMS or channels%GROUPS:raise ValueError('Four divisible channel groups required')
        self.arm,self.channels,self.kernel_size,self.row_chunk=arm,channels,kernel_size,row_chunk
        hidden=max(8,min(64,channels//4))
        self.norm=LayerNorm(channels,'WithBias')
        # Preserve raw per-position mean/std, alongside normalized features.
        self.condition=nn.Conv2d(channels+2,hidden,1)
        self.context=nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden)
        self.kernel_generator=nn.Conv2d(hidden,GROUPS*kernel_size**2,1)
        self.gain_generator=nn.Conv2d(hidden,GROUPS*2,1)
        for layer in (self.context,self.kernel_generator,self.gain_generator):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        center=torch.zeros(kernel_size,kernel_size);center[kernel_size//2,kernel_size//2]=1
        self.register_buffer('identity_kernel',center)
        fy=torch.fft.fftfreq(kernel_size)[:,None];fx=torch.fft.rfftfreq(kernel_size)[None,:]
        radius=(fy.square()+fx.square()).sqrt();low=(radius<=radius.max()/2).float()
        self.register_buffer('group_masks',torch.stack((low,1-low)))
        self.audit_mode='native';self.neutral_gains=False;self.force_shared=False
        self.collect_diagnostics=False;self.latest_stats={}

    @torch.no_grad()
    def tie_parameters_(self):
        for layer in (self.kernel_generator,self.gain_generator):
            for p in (layer.weight,layer.bias):
                view=p.reshape(GROUPS,-1,*p.shape[1:])
                view.copy_(shared_field(view.unsqueeze(0))[0])

    def correction_kernels(self,current):
        b,_,h,w=current.shape;k=self.kernel_size
        with torch.autocast(device_type=current.device.type,enabled=False):
            x=current.float()
            mean=x.mean(1,keepdim=True)
            std=(x-mean).square().mean(1,keepdim=True).clamp_min(1e-12).sqrt()
            point=F.gelu(self.condition(torch.cat((self.norm(x),mean,std),1)))
            context=point+self.context(point)*(0 if self.audit_mode=='no_context' else 1)
            residual=self.kernel_generator(context).reshape(b,GROUPS,k*k,h,w).permute(0,1,3,4,2).reshape(b,GROUPS,h,w,k,k)
            delta=2*self.gain_generator(context).reshape(b,GROUPS,2,h,w).sigmoid().permute(0,1,3,4,2)-1
            if self.neutral_gains:delta=delta*0
            if self.arm=='grouped_flat' or self.audit_mode=='flat_groups':
                delta=delta.mean(-1,keepdim=True).expand_as(delta)
            response=torch.einsum('bghwn,nij->bghwij',delta,self.group_masks)
            kernels=torch.fft.irfft2(torch.fft.rfft2(residual,norm='ortho')+
                torch.fft.rfft2(self.identity_kernel+residual,norm='ortho')*response,s=(k,k),norm='ortho')
            raw=kernels
            if self.arm in ('local','channel') or self.force_shared or self.audit_mode=='tie_groups':
                kernels=shared_field(kernels)
            if self.collect_diagnostics:
                self.latest_stats=dict(gain_mean=(delta+1).detach().mean(),
                    gain_spatial_std=delta.detach().std((2,3),unbiased=False).mean(),
                    gain_frequency_difference=(delta[...,0]-delta[...,1]).detach().abs().mean(),
                    correction_kernel_rms=kernels.detach().square().mean().sqrt(),
                    kernel_spatial_std=kernels.detach().std((2,3),unbiased=False).mean(),
                    kernel_group_std=kernels.detach().std(1,unbiased=False).mean(),
                    unconstrained_group_std=raw.detach().std(1,unbiased=False).mean())
            if self.audit_mode=='mean_kernel':kernels=kernels.mean((2,3),keepdim=True).expand_as(kernels)
            elif self.audit_mode=='shuffle_kernel':kernels=kernels.roll((max(1,h//2),max(1,w//3)),(2,3))
            elif self.audit_mode=='identity_kernel':kernels=kernels*0
            return kernels

    def forward(self,value,current):
        if value.shape!=current.shape:raise ValueError('Value/condition shapes must match')
        kernels=self.correction_kernels(current)
        b,c,h,w=value.shape;k=self.kernel_size
        # Group -> batch: no mixing across samples or channel groups.
        grouped=value.reshape(b,GROUPS,c//GROUPS,h,w).reshape(b*GROUPS,c//GROUPS,h,w)
        corrected=apply_local_kernels(grouped,kernels.reshape(b*GROUPS,h,w,k,k),
            self.row_chunk,recompute=torch.is_grad_enabled()).reshape(b,c,h,w)
        return value+corrected


def slice_projection(layer,index):
    """Copy K or V half of a trained Fre tail projection."""
    channels=layer.out_channels//2
    groups=channels if layer.groups==layer.in_channels else 1
    result=nn.Conv2d(channels if groups>1 else layer.in_channels,channels,
        layer.kernel_size,padding=layer.padding,groups=groups,bias=layer.bias is not None)
    with torch.no_grad():
        result.weight.copy_(layer.weight[index*channels:(index+1)*channels])
        if result.bias is not None:result.bias.copy_(layer.bias[index*channels:(index+1)*channels])
    return result


class ChannelRelation(nn.Module):
    """A(S) across channels, not across image pixels. V is already aggregated."""
    def __init__(self,previous):
        super().__init__()
        self.heads=previous.num_head
        self.q=copy.deepcopy(previous.q);self.q_dw=copy.deepcopy(previous.q_dwconv)
        self.k=slice_projection(previous.kv,0);self.k_dw=slice_projection(previous.kv_dwconv,0)
        self.temperature=nn.Parameter(previous.temperature.detach().clone())
        self.audit_mode='native';self.collect_diagnostics=False;self.latest_stats={}

    def forward(self,current,value):
        b,c,h,w=current.shape;heads=self.heads;d=c//heads
        q=self.q_dw(self.q(current)).reshape(b,heads,d,h*w)
        k=self.k_dw(self.k(current)).reshape(b,heads,d,h*w)
        q,k=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
        attention=(q@k.transpose(-2,-1)*self.temperature).softmax(-1)
        if self.collect_diagnostics:
            self.latest_stats=dict(channel_diagonal_mass=attention.detach().diagonal(dim1=-2,dim2=-1).mean(),
                channel_entropy=-(attention.detach().float().clamp_min(1e-12).log()*attention.detach().float()).sum(-1).mean())
        if self.audit_mode=='identity_attention':
            attention=torch.eye(d,device=current.device,dtype=attention.dtype)[None,None].expand_as(attention)
        elif self.audit_mode=='uniform_attention':attention=torch.ones_like(attention)/d
        elif self.audit_mode=='shuffle_attention':attention=attention.roll(max(1,d//2),-1)
        return (attention@value.reshape(b,heads,d,h*w)).reshape(b,c,h,w)


class RecoveryFre(nn.Module):
    def __init__(self,previous,arm):
        super().__init__()
        self.arm=arm
        channels=previous.para1.numel();old=previous.channel_cross_agg
        self.para1=nn.Parameter(previous.para1.detach().clone())
        self.para2=nn.Parameter(previous.para2.detach().clone())
        self.value=slice_projection(old.kv,1);self.value_dw=slice_projection(old.kv_dwconv,1)
        self.core=GroupedKernel(channels,arm)
        self.mixer=ChannelRelation(old) if arm!='local' else None
        self.readout=copy.deepcopy(old.project_out)

    def forward(self,image,current):
        if self.core.audit_mode=='bypass_fre':return current
        value=self.value_dw(self.value(current))
        recovered=self.core(value,current)
        if self.mixer is not None:
            self.mixer.audit_mode=self.core.audit_mode
            self.mixer.collect_diagnostics=self.core.collect_diagnostics
            recovered=self.mixer(current,recovered)
        payload=self.readout(recovered)
        if self.core.collect_diagnostics:
            self.core.latest_stats.update(payload_rms=payload.detach().float().square().mean().sqrt(),
                recovered_value_rms=recovered.detach().float().square().mean().sqrt())
        return self.para1*payload+self.para2*current
