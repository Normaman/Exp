"""Two-input adaptation of StarIR StarModule (MIT; pinned under third_party).

The frequency projection consumes low-guided features and the spatial value
projection consumes high-guided features. These are learned features, not
guaranteed physically separated clean/dirty bands. StarIR's channel modulation
is retained, without the old expert implementation's added 1+ multiplier.
"""
import torch
from torch import nn
import torch.nn.functional as F

from net.model_original import FreRefine
from third_party.starir_reference.official_all_in_one_model import StarModule


class CrossBandStar(StarModule):
    def __init__(self, dim):
        super().__init__(dim, bias=False)

    def frequency(self, value, identity=False):
        if identity:
            return value.float()
        b,c,h,w=value.shape;p=self.patch_size
        ph,pw=(-h)%p,(-w)%p
        with torch.autocast(device_type=value.device.type,enabled=False):
            padded=value.float()
            if pw:padded=F.pad(padded,(0,pw,0,0),mode='reflect' if pw<w else 'replicate')
            if ph:padded=F.pad(padded,(0,0,0,ph),mode='reflect' if ph<h else 'replicate')
            rows,columns=padded.shape[-2]//p,padded.shape[-1]//p
            patches=padded.reshape(b,c,rows,p,columns,p).permute(0,1,2,4,3,5).contiguous()
            spectrum=torch.fft.rfft2(patches,dim=(-2,-1))
            filtered=torch.fft.irfft2(spectrum*self.fft_FSAS.float(),s=(p,p),dim=(-2,-1))
            filtered=filtered.permute(0,1,2,4,3,5).reshape(b,c,rows*p,columns*p)
            return filtered[:,:,:h,:w]

    def forward(self, low, high, identity_frequency=False):
        if low.shape!=high.shape:raise ValueError('Band shapes must match')
        # Split the official 2C projection across two sources, preserving its
        # parameterization. For low==high this reduces to the official module.
        q=F.conv2d(low,self.to_hidden.weight[:self.dim])
        v=F.conv2d(high,self.to_hidden.weight[self.dim:])
        q,v=self.to_hidden_dw(torch.cat((q,v),1)).chunk(2,1)
        spectral=self.norm(self.frequency(q,identity_frequency))
        mixed=self.spatial(v)*spectral
        return self.project_out(self.plain_channel(mixed)*mixed)


class ConvInteraction(nn.Module):
    """Ordinary local mixing with nearly the same active parameter count."""
    def __init__(self,dim):
        super().__init__()
        star_parameters=4*dim*dim+70*dim
        hidden=max(1,round(star_parameters/(3*dim+49)))
        self.block=nn.Sequential(nn.Conv2d(2*dim,hidden,1,bias=False),nn.GELU(),
            nn.Conv2d(hidden,hidden,7,padding=3,groups=hidden,bias=False),nn.GELU(),
            nn.Conv2d(hidden,dim,1,bias=False))

    def forward(self,low,high):return self.block(torch.cat((low,high),1))


class ReplacementRefine(FreRefine):
    def __init__(self,dim,mode):
        super().__init__(dim)
        if mode not in ('star','conv'):raise ValueError(mode)
        self.mode=mode
        self.replacement=CrossBandStar(dim) if mode=='star' else ConvInteraction(dim)
        self.register_buffer('replacement_progress',torch.zeros(()))
        self._progress=0.
        self.audit_mode='native';self.capture=False;self.cache=None
        # These original gates are a temporary migration bridge and audit
        # reference only. At progress1 native inference never executes them.
        self.SpatialGate.requires_grad_(False)
        self.ChannelGate.requires_grad_(False)

    def set_progress(self,progress):
        if not 0<=progress<=1:raise ValueError('Invalid replacement progress')
        self.replacement_progress.fill_(progress)
        self._progress=float(torch.tensor(progress,dtype=self.replacement_progress.dtype))

    def _load_from_state_dict(self,state,prefix,*args):
        value=state.get(prefix+'replacement_progress')
        if value is not None and (value.shape!=torch.Size([]) or not torch.isfinite(value) or not 0<=float(value)<=1):
            raise RuntimeError('Invalid saved replacement progress')
        super()._load_from_state_dict(state,prefix,*args)
        self._progress=float(self.replacement_progress)

    def legacy(self,low,high):
        return low*self.SpatialGate(high)+high*self.ChannelGate(low)

    def forward(self,low,high):
        alpha=self._progress
        if self.audit_mode=='original' or (alpha==0 and self.audit_mode=='native'):
            return self.proj(self.legacy(low,high))
        if self.audit_mode=='shuffle_low':low=low.roll((low.shape[-2]//2,low.shape[-1]//2),dims=(-2,-1))
        elif self.audit_mode not in ('native','identity_frequency'):raise ValueError(self.audit_mode)
        if self.audit_mode=='identity_frequency' and self.mode!='star':raise ValueError('Frequency audit applies to star only')
        base=.5*(low+high)
        correction=(self.replacement(low,high,identity_frequency=self.audit_mode=='identity_frequency')
                    if self.mode=='star' else self.replacement(low,high))
        revised=base+correction
        if self.capture:
            self.cache=dict(correction_rms=correction.detach().float().square().mean().sqrt(),
                relative_change=correction.detach().float().norm()/base.detach().float().norm().clamp_min(1e-12))
        aggregate=revised if alpha==1 else (1-alpha)*self.legacy(low,high)+alpha*revised
        return self.proj(aggregate)
