"""StarIR adaptation, MIT; pinned source/license in third_party/starir_reference.

The core replaces encoder B's content/reference operator. It does not stack
StarIR over the previous window-matching core or add another image encoder.
"""
import torch
from torch import nn
import torch.nn.functional as F

from third_party.starir_reference.official_all_in_one_model import (
    StarModule as ReferenceStarModule, DFFN as ReferenceDFFN, LayerNorm)
from experiments.highres_structure.operators import FullResolutionEncoder, DetailFirstStage, DetailContextEncoder as BaseContextEncoder


def window_filter(value,response,window=8):
    batch,channels,height,width=value.shape
    with torch.autocast(device_type=value.device.type,enabled=False):
        x=value.float()
        dh,dw=(-height)%window,(-width)%window
        if dw:x=F.pad(x,(0,dw,0,0),mode='reflect' if dw<width else 'replicate')
        if dh:x=F.pad(x,(0,0,0,dh),mode='reflect' if dh<height else 'replicate')
        rows,cols=x.shape[-2]//window,x.shape[-1]//window
        patches=x.reshape(batch,channels,rows,window,cols,window).permute(0,1,2,4,3,5).contiguous()
        spectrum=torch.fft.rfft2(patches,dim=(-2,-1))
        restored=torch.fft.irfft2(spectrum*response.float(),s=(window,window),dim=(-2,-1))
        return restored.permute(0,1,2,4,3,5).reshape(batch,channels,rows*window,cols*window)[:,:,:height,:width]


class SpatialFrequency(ReferenceStarModule):
    def __init__(self,channels):
        super().__init__(channels,False)
        self.audit_mode='native';self.capture=False;self.cache=None

    def forward(self,x):
        q,v=self.to_hidden_dw(self.to_hidden(x)).split((self.dim,self.dim),1)
        response=torch.ones_like(self.fft_FSAS) if self.audit_mode in ('identity_star_filter','identity_filters') else self.fft_FSAS
        frequency=self.norm(window_filter(q,response))
        spatial=self.spatial(v)
        mixed=spatial*frequency
        channel=self.plain_channel(mixed)
        out=mixed if self.audit_mode=='no_channel_modulation' else channel*mixed
        if self.capture:
            rms=lambda value:value.detach().float().square().mean().sqrt()
            self.cache=dict(spatial_rms=rms(spatial),frequency_rms=rms(frequency),
                channel_multiplier_rms=rms(channel),before_channel_rms=rms(mixed),after_channel_rms=rms(out))
        return self.project_out(out)


class FrequencyFeedForward(ReferenceDFFN):
    def __init__(self,channels):
        super().__init__(channels,2.66,False)
        self.audit_mode='native'

    def forward(self,x):
        x1,x2=self.dwconv(self.project_in(x)).chunk(2,1)
        value=self.project_out(F.gelu(x1)*x2)
        response=torch.ones_like(self.fft) if self.audit_mode in ('identity_ffn_filter','identity_filters') else self.fft
        return window_filter(value,response)


class StarCore(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.norm1=LayerNorm(channels,'WithBias');self.attn=SpatialFrequency(channels)
        self.norm2=LayerNorm(channels,'WithBias');self.ffn=FrequencyFeedForward(channels)
        self.audit_mode='native';self.capture=False;self.cache=None

    def forward(self,x):
        if self.audit_mode=='no_core':return x
        self.attn.audit_mode=self.ffn.audit_mode=self.audit_mode
        self.attn.capture=self.capture;self.attn.cache=None
        try:
            result=x+self.attn(self.norm1(x))
            result=result+self.ffn(self.norm2(result))
            if self.capture:
                rms=lambda value:value.detach().float().square().mean().sqrt()
                self.cache={**(self.attn.cache or {}),
                    'core_change_rms':rms(result-x),'core_relative_change':rms(result-x)/rms(x).clamp_min(1e-8)}
            return result
        finally:self.attn.capture=False;self.attn.cache=None


class ConvCore(nn.Module):
    def __init__(self,channels):
        super().__init__()
        with torch.random.fork_rng(devices=[]):target=sum(p.numel() for p in StarCore(channels).parameters())
        width=min(range(1,16*channels+1),key=lambda h:abs((2*channels+51)*h+channels-target))
        self.body=nn.Sequential(nn.Conv2d(channels,width,1),nn.GELU(),
            nn.Conv2d(width,width,7,padding=3,groups=width),nn.GELU(),nn.Conv2d(width,channels,1))
        self.audit_mode='native';self.capture=False;self.cache=None

    def forward(self,x):
        return x if self.audit_mode=='no_core' else x+self.body(x)


class SpectralDetailEncoder(nn.Module):
    """Encoder-B HxW stage: stem -> replaced core -> learned feature channels."""
    def __init__(self,channels,image_channels,arm):
        super().__init__()
        if arm not in ('star','conv'):raise ValueError(arm)
        self.appearance=nn.Conv2d(image_channels,channels-image_channels,3,padding=1)
        # Construct shared heads before the cores so both arms initialize them identically.
        self.output=nn.Conv2d(channels,channels-image_channels,1)
        self.core=StarCore(channels) if arm=='star' else ConvCore(channels)
        self.audit_mode='native';self.capture=False;self.cache=None

    def forward(self,image):
        if self.audit_mode=='bypass':
            return torch.cat((image,image.new_zeros(image.shape[0],self.appearance.out_channels,*image.shape[-2:])),1)
        appearance=self.appearance(image);feature=torch.cat((image,appearance),1)
        self.core.audit_mode=self.audit_mode;self.core.capture=self.capture;self.core.cache=None
        try:
            processed=self.core(feature)
            result=torch.cat((image,appearance+self.output(processed)),1)
            if self.capture:
                self.cache=dict(feature_rms=result.detach().float().square().mean().sqrt(),**(self.core.cache or {}))
            return result
        finally:self.core.capture=False;self.core.cache=None


class DetailContextEncoder(BaseContextEncoder):
    def __init__(self,previous,image_channels,arm):
        nn.Module.__init__(self)
        width=previous.stages[0].project.out_channels
        self.detail_encoder=(FullResolutionEncoder(width,image_channels,'match') if arm=='match'
                             else SpectralDetailEncoder(width,image_channels,arm))
        self.stages=previous.stages
        self.stages[0]=DetailFirstStage(self.stages[0],width,image_channels)
