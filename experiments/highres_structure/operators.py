import math

import torch
from torch import nn
import torch.nn.functional as F


class WindowReferences(nn.Module):
    """Independent input descriptor selects content V across two window grids."""
    def __init__(self,channels,descriptor_channels,window=8):
        super().__init__()
        self.window=window;self.heads=math.gcd(channels,4);self.key_dim=8
        self.qk=nn.Conv2d(descriptor_channels,2*self.heads*self.key_dim,1,bias=False)
        self.log_temperature=nn.Parameter(torch.full((self.heads,1,1),math.log(2.)))
        self.relative_bias=nn.Parameter(torch.zeros(self.heads,(2*window-1)**2))
        coordinates=torch.stack(torch.meshgrid(torch.arange(window),torch.arange(window),indexing='ij'),-1).reshape(-1,2)
        offsets=coordinates[:,None]-coordinates[None]
        index=(offsets[...,0]+window-1)*(2*window-1)+offsets[...,1]+window-1
        self.register_buffer('relative_index',index,persistent=False)
        self.capture=False;self.entropy=None

    def _grid(self,q,k,value,shift,uniform):
        batch,channels,height,width=value.shape
        window=self.window;heads=self.heads
        right=(-(width+shift))%window;bottom=(-(height+shift))%window
        padding=(shift,right,shift,bottom)
        ph,pw=height+shift+bottom,width+shift+right
        def partition(x,dim):
            x=F.pad(x,padding)
            return x.reshape(batch,heads,dim,ph//window,window,pw//window,window).permute(0,3,5,1,4,6,2).reshape(-1,heads,window*window,dim)
        query,key=partition(q,self.key_dim),partition(k,self.key_dim)
        content=partition(value,channels//heads)
        valid=F.pad(value.new_ones(batch,1,height,width),padding)
        valid=valid.reshape(batch,1,ph//window,window,pw//window,window).permute(0,2,4,1,3,5).reshape(-1,1,1,window*window).bool()
        with torch.autocast(device_type=value.device.type,enabled=False):
            if uniform:logits=torch.zeros((*query.shape[:-1],window*window),device=value.device,dtype=torch.float32)
            else:
                logits=F.normalize(query.float(),dim=-1)@F.normalize(key.float(),dim=-1).transpose(-1,-2)
                logits=logits*self.log_temperature.float().exp().clamp(.1,20.)
                logits=logits+self.relative_bias.float()[:,self.relative_index]
            # Finite minimum also handles all-padding windows without NaNs.
            weights=logits.masked_fill(~valid,torch.finfo(torch.float32).min).softmax(-1)
            weights=weights*valid
            entropy=(-(weights.detach()*weights.detach().clamp_min(1e-12).log()).sum(-1).mean()
                     if self.capture else value.new_zeros((),dtype=torch.float32))
        aggregate=weights.to(content.dtype)@content
        result=aggregate.reshape(batch,ph//window,pw//window,heads,window,window,channels//heads).permute(0,3,6,1,4,2,5).reshape(batch,channels,ph,pw)
        return result[:,:,shift:shift+height,shift:shift+width],entropy

    def forward(self,value,descriptor,mode='native'):
        if mode=='self':return value
        if mode=='shuffle':
            descriptor=torch.roll(descriptor,(max(1,value.shape[-2]//2),max(1,value.shape[-1]//2)),(-2,-1))
        q,k=self.qk(descriptor).chunk(2,1)
        native,e0=self._grid(q,k,value,0,mode=='uniform')
        shifted,e1=self._grid(q,k,value,self.window//2,mode=='uniform')
        if self.capture:self.entropy=(e0+e1)*.5
        return (native+shifted)*.5


class FullResolutionEncoder(nn.Module):
    """The full-resolution first stage of encoder B, not a third image stream."""
    def __init__(self,channels,image_channels,arm):
        super().__init__()
        if arm not in ('conv','match') or channels<=image_channels:raise ValueError((arm,channels))
        self.arm=arm;self.image_channels=image_channels
        descriptor_channels=max(8,min(32,channels))
        self.appearance=nn.Conv2d(image_channels,channels-image_channels,3,padding=1)
        self.value_encoder=nn.Sequential(nn.Conv2d(channels,channels,1),nn.GELU(),
            nn.Conv2d(channels,channels,3,padding=1,groups=channels),nn.GELU(),
            nn.Conv2d(channels,channels,3,padding=2,dilation=2,groups=channels),nn.GELU(),
            nn.Conv2d(channels,channels,1))
        self.descriptor=nn.Sequential(nn.Conv2d(3*image_channels,descriptor_channels,3,padding=1),nn.GELU(),
            nn.Conv2d(descriptor_channels,descriptor_channels,3,padding=1,groups=descriptor_channels),nn.GELU(),
            nn.Conv2d(descriptor_channels,descriptor_channels,1))
        if arm=='match':self.references=WindowReferences(channels,descriptor_channels)
        else:
            with torch.random.fork_rng(devices=[]):
                target=sum(p.numel() for p in WindowReferences(channels,descriptor_channels).parameters())
            width=min(range(1,8*channels+1),key=lambda h:abs((2*channels+descriptor_channels+51)*h+channels-target))
            self.references=nn.Sequential(nn.Conv2d(channels+descriptor_channels,width,1),nn.GELU(),
                nn.Conv2d(width,width,7,padding=3,groups=width),nn.GELU(),nn.Conv2d(width,channels,1))
        # Learned extra channels; raw RGB is retained separately for exact carrier transfer.
        self.output=nn.Conv2d(2*channels,channels-image_channels,1)
        self.audit_mode='native';self.capture=False;self.cache=None

    def forward(self,image):
        if self.audit_mode=='bypass':
            return torch.cat((image,image.new_zeros(image.shape[0],self.appearance.out_channels,*image.shape[-2:])),1)
        appearance=self.appearance(image)
        feature=torch.cat((image,appearance),1)
        smooth=lambda size:F.avg_pool2d(F.pad(image,((size-1)//2,)*4,mode='replicate'),size,1)
        descriptor=self.descriptor(torch.cat((image,smooth(3),smooth(5)),1))
        value=self.value_encoder(feature)
        if self.arm=='match':
            self.references.capture=self.capture;self.references.entropy=None
            mode=self.audit_mode if self.audit_mode in ('self','uniform','shuffle') else 'native'
            aggregate=self.references(value,descriptor,mode)
        elif self.audit_mode=='self':aggregate=value
        else:aggregate=self.references(torch.cat((value,descriptor),1))
        learned=self.output(torch.cat((value,aggregate-value),1))
        result=torch.cat((image,appearance+learned),1)
        if self.capture:
            self.cache=dict(feature_rms=result.detach().float().square().mean().sqrt())
            if self.arm=='match' and self.references.entropy is not None:self.cache['reference_entropy']=self.references.entropy
        if self.arm=='match':self.references.capture=False;self.references.entropy=None
        return result


class DetailFirstStage(nn.Module):
    """Preserve original RGB down-projection; new feature columns start at zero."""
    def __init__(self,previous,feature_channels,image_channels):
        super().__init__()
        self.project=previous.project;self.local=previous.local
        self.image_channels=image_channels;self.use_detail=True
        self.detail_project=nn.Conv2d(feature_channels-image_channels,self.project.out_channels,3,padding=1,bias=False)
        nn.init.zeros_(self.detail_project.weight)

    def forward(self,full):
        down=F.avg_pool2d(full,2)
        value=self.project(down[:,:self.image_channels])
        if self.use_detail:value=value+self.detail_project(down[:,self.image_channels:])
        return value+self.local(value)


class DetailContextEncoder(nn.Module):
    """Encoder B: RGB -> full-resolution features -> H/2 -> H/4 -> H/8."""
    def __init__(self,previous,image_channels,arm):
        super().__init__()
        width=previous.stages[0].project.out_channels
        self.detail_encoder=FullResolutionEncoder(width,image_channels,arm)
        self.stages=previous.stages
        self.stages[0]=DetailFirstStage(self.stages[0],width,image_channels)

    @property
    def audit_mode(self):return self.detail_encoder.audit_mode

    @audit_mode.setter
    def audit_mode(self,value):self.detail_encoder.audit_mode=value

    def forward(self,image):
        from torch.utils.checkpoint import checkpoint
        full=(checkpoint(self.detail_encoder,image,use_reentrant=False)
              if self.training and torch.is_grad_enabled() else self.detail_encoder(image))
        value=full;scales=[]
        self.stages[0].use_detail=self.audit_mode not in ('bypass','no_coarse_injection')
        try:
            for stage in self.stages:
                value=stage(value);scales.append(value)
        finally:self.stages[0].use_detail=True
        return full,scales
