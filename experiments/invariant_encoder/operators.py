import math
import torch
from torch import nn
import torch.nn.functional as F
from net.model_original import Attention

WINDOW=8


def windows(x, window=WINDOW):
    b,c,h,w=x.shape
    ph,pw=(h+window-1)//window*window,(w+window-1)//window*window
    x=F.pad(x,(0,pw-w,0,ph-h))
    return x.reshape(b,c,ph//window,window,pw//window,window).permute(0,2,4,3,5,1).reshape(-1,window*window,c)


def from_windows(tokens, shape, window=WINDOW):
    b,c,h,w=shape;ph,pw=(h+window-1)//window*window,(w+window-1)//window*window
    x=tokens.reshape(b,ph//window,pw//window,window,window,c).permute(0,5,1,3,2,4).reshape(b,c,ph,pw)
    return x[:,:,:h,:w]


def reference_mask(shape, device, window=WINDOW):
    b,_,h,w=shape
    valid=windows(torch.ones(1,1,h,w,device=device),window)[:,:,0].bool()
    identity=torch.eye(window*window,device=device,dtype=torch.bool)
    allowed=valid[:,None,:]&~identity[None]
    # A single valid pixel has no non-self reference. Only then allow self.
    allowed=allowed|(~allowed.any(-1,keepdim=True)&identity[None])
    return allowed.repeat(b,1,1)


@torch.no_grad()
def clean_relations(clean,size,window=WINDOW):
    """Fixed RGB/contrast descriptors; a training proxy, not semantic labels."""
    x=F.interpolate(clean.detach().float(),size=size,mode='bilinear',align_corners=False)
    b,c,h,w=x.shape
    patches=F.unfold(F.pad(x,(1,1,1,1),mode='replicate'),3).reshape(b,c,9,h,w)
    mean=patches.mean(2,keepdim=True)
    centered=(patches-mean)/(patches.sub(mean).square().mean((1,2),keepdim=True)+.02**2).sqrt()
    # Retain photometric compatibility as well as contrast-normalized texture.
    descriptor=torch.cat((centered.flatten(1,2),2*x,2*mean[:,:,0],x.new_ones(b,1,h,w)),1)
    t=F.normalize(windows(descriptor,window),dim=-1,eps=1e-6)
    logits=(t@t.transpose(-2,-1))*5.
    return logits.masked_fill(~reference_mask(x.shape,x.device,window),-1e4).softmax(-1).detach()


class StructureCode(nn.Module):
    def __init__(self,channels,width):
        super().__init__()
        self.stem=nn.Conv2d(channels,width,1,bias=False)
        self.detail=nn.Sequential(nn.Conv2d(width,width,3,padding=1,groups=width),nn.GELU(),nn.Conv2d(width,width,1))
        nn.init.zeros_(self.detail[-1].weight);nn.init.zeros_(self.detail[-1].bias)

    def forward(self,x):
        code=self.stem(x)
        return code+self.detail(code)


class EncoderStructureAttention(Attention):
    """Structure-guided Q/K preconditioning, retaining native channel attention.

    C generates spatial reference weights. These weights filter Q/K before
    channel correlations are computed; V and channel-value aggregation retain
    their pretrained meaning. A bounded fixed schedule controls preprocessing,
    without a learned residual/output gamma that could disable the new path.
    """
    def __init__(self,dim,num_heads,bias):
        super().__init__(dim,num_heads,bias)
        width=max(num_heads*4,(dim//4//num_heads)*num_heads)
        self.structure=StructureCode(dim,width)
        self.structure_q=nn.Linear(width,width,bias=False)
        self.structure_k=nn.Linear(width,width,bias=False)
        nn.init.eye_(self.structure_q.weight);nn.init.eye_(self.structure_k.weight)
        self.structure_log_temperature=nn.Parameter(torch.tensor(math.log(5.)))
        self.progress=0.;self.strength=.25;self.audit_mode='native';self.capture=False;self.cached_input=None;self.oracle_clean=None

    def initialize_structure_from_source(self):
        with torch.no_grad():self.structure.stem.weight.copy_(self.qkv.weight[:self.structure.stem.out_channels])

    def relations(self,x,mode='native'):
        code=windows(self.structure(x));b,n,d=code.shape;heads=self.num_heads
        q=self.structure_q(code).reshape(b,n,heads,d//heads).transpose(1,2)
        k=self.structure_k(code).reshape(b,n,heads,d//heads).transpose(1,2)
        if mode=='shuffle':k=torch.roll(k,max(1,n//2),2)
        with torch.autocast(device_type=x.device.type,enabled=False):
            logits=(F.normalize(q.float(),dim=-1)@F.normalize(k.float(),dim=-1).transpose(-2,-1))
            logits=logits*self.structure_log_temperature.float().exp().clamp(.1,20.)
            if mode=='uniform':logits=torch.zeros_like(logits)
            return logits.masked_fill(~reference_mask(x.shape,x.device)[:,None],-1e4).log_softmax(-1)

    def forward(self,x):
        if self.capture:self.cached_input=x.detach()
        if self.progress==0. or self.audit_mode=='legacy':return super().forward(x)
        if self.audit_mode=='oracle':
            if self.oracle_clean is None:raise RuntimeError('Oracle audit needs an explicit clean reference; native inference never uses it')
            probability=clean_relations(self.oracle_clean,x.shape[-2:])[:,None].expand(-1,self.num_heads,-1,-1)
        else:probability=self.relations(x,self.audit_mode).exp()
        q,k,v=self.qkv_dwconv(self.qkv(x)).chunk(3,dim=1)
        alpha=self.strength*self.progress
        filtered=[]
        for value in (q,k):
            tokens=windows(value);b,n,c=tokens.shape
            tokens=tokens.reshape(b,n,self.num_heads,c//self.num_heads).transpose(1,2)
            updated=(1-alpha)*tokens+alpha*(probability.to(tokens.dtype)@tokens)
            filtered.append(from_windows(updated.transpose(1,2).reshape(b,n,c),x.shape))
        batch,channels,h,w=x.shape
        split=lambda value:value.reshape(batch,self.num_heads,channels//self.num_heads,h*w)
        q,k=F.normalize(split(filtered[0]),dim=-1),F.normalize(split(filtered[1]),dim=-1)
        weights=((q@k.transpose(-2,-1))*self.temperature).softmax(-1)
        output=(weights@split(v)).reshape(batch,channels,h,w)
        return self.project_out(output)
