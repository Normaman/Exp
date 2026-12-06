"""Direct four-band x spatial-window VALUE aggregation.

No learned analysis/inverse cancellation, no A-A0 weighting, no independent
restorer bypass, no image-shared alpha, no old FreRefine or terminal CA.
Haar bands are feature coordinates, NOT semantic clean/degradation classes.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.local_band_transfer_v2.operators import haar_analysis,haar_synthesis

ARMS = ("joint","intra")
AUDITS = ("native","no_cross","uniform_attention","identity_references","shuffle_condition","off")


class WaveletCondition(nn.Module):
    """Aligned SIGNED RGB Haar bands; no FFT, magnitudes or soft cutoffs."""
    def __init__(self,width=24):
        super().__init__()
        self.embed = nn.Sequential(nn.Conv2d(3,width,3,padding=1),nn.GELU(),
            nn.Conv2d(width,width,3,padding=1,groups=width))

    def forward(self,image,feature_size):
        image = F.interpolate(image.float(),feature_size,mode="bilinear",align_corners=False,antialias=True)
        bands,_ = haar_analysis(image)
        b,c,h,w = bands[0].shape
        embedded = self.embed(torch.stack(bands,1).reshape(b*4,c,h,w))
        return embedded.reshape(b,4,embedded.shape[1],h,w)


class JointBandWindow(nn.Module):
    def __init__(self,channels,context=24,heads=4,window=4,arm="joint"):
        super().__init__()
        if arm not in ARMS or window < 2 or heads < 1:
            raise ValueError("Invalid joint-window configuration")
        self.channels,self.context,self.heads,self.window,self.arm = channels,context,heads,window,arm
        self.inner = max(heads,(min(64,max(24,channels//4))//heads)*heads)
        self.norm = nn.LayerNorm(channels)
        self.condition_norm = nn.LayerNorm(context)
        self.band_embedding = nn.Parameter(torch.empty(4,channels))
        nn.init.normal_(self.band_embedding,std=.02)
        self.qk = nn.Linear(channels+context,2*self.inner,bias=False)
        self.values = nn.ModuleList(nn.Linear(channels,self.inner,bias=False) for _ in range(4))
        self.outputs = nn.ModuleList(nn.Linear(self.inner,channels,bias=False) for _ in range(4))
        # ONE zero output head, with NONZERO inherited para1 outside. It opens
        # at the first step; Q/K/V begin receiving gradients after it opens.
        # No second zero gate or free restoration path can bypass attention.
        for output in self.outputs:
            nn.init.zeros_(output.weight)
        self.log_temperature = nn.Parameter(torch.full((heads,1,1),math.log(2.)))
        self.spatial_bias = nn.Parameter(torch.zeros(heads,(2*window-1)**2))
        self.band_bias = nn.Parameter(torch.zeros(heads,4,4))
        xy = torch.stack(torch.meshgrid(torch.arange(window),torch.arange(window),indexing="ij")).flatten(1)
        delta = xy[:,:,None]-xy[:,None,:]+window-1
        self.register_buffer("relative_index",delta[0]*(2*window-1)+delta[1],persistent=False)
        self.audit,self.latest_stats = "native",{}

    def _partition(self,value):
        b,bands,h,w,d = value.shape
        n = self.window
        return value.reshape(b,bands,h//n,n,w//n,n,d).permute(0,2,4,1,3,5,6).reshape(-1,bands*n*n,d)

    def _unpartition(self,tokens,b,h,w):
        n = self.window
        return tokens.reshape(b,h//n,w//n,4,n,n,self.inner).permute(0,3,1,4,2,5,6).reshape(b,4,h,w,self.inner)

    def _allowed(self,h,w,ph,pw,shift,device):
        n = self.window
        valid = torch.zeros(1,4,ph,pw,1,device=device,dtype=torch.bool)
        valid[:,:,:h,:w] = True
        if shift:
            valid = valid.roll((-shift,-shift),(2,3))
        keys = self._partition(valid)[...,0]
        regions = torch.zeros(1,4,ph,pw,1,device=device,dtype=torch.long)
        if shift:
            count = 0
            for ys in (slice(0,-n),slice(-n,-shift),slice(-shift,None)):
                for xs in (slice(0,-n),slice(-n,-shift),slice(-shift,None)):
                    regions[:,:,ys,xs] = count
                    count += 1
        ids = self._partition(regions)[...,0]
        allowed = (ids[:,:,None] == ids[:,None,:]) & keys[:,None,:]
        bands = torch.arange(4,device=device).repeat_interleave(n*n)
        if self.arm == "intra" or self.audit == "no_cross":
            allowed = allowed & (bands[:,None] == bands[None,:])[None]
        if self.audit == "identity_references":
            allowed = allowed & torch.eye(4*n*n,device=device,dtype=torch.bool)[None]
        # Padded queries may have no keys; self fallback is discarded later.
        empty = ~allowed.any(-1,keepdim=True)
        return allowed | (empty & torch.eye(4*n*n,device=device,dtype=torch.bool)[None])

    def _attend(self,q,k,v,shift):
        b,_,h,w,_ = q.shape
        n,p = self.window,self.window**2
        ph,pw = ((h+n-1)//n)*n,((w+n-1)//n)*n
        def pad(value):
            value = F.pad(value.permute(0,1,4,2,3),(0,pw-w,0,ph-h)).permute(0,1,3,4,2)
            return value.roll((-shift,-shift),(2,3)) if shift else value
        def tokens(value):
            x = self._partition(pad(value))
            return x.reshape(x.shape[0],4*p,self.heads,self.inner//self.heads).transpose(1,2)
        qt,kt,vt = map(tokens,(q,k,v))
        with torch.autocast(device_type=q.device.type,enabled=False):
            logits = (F.normalize(qt.float(),dim=-1) @ F.normalize(kt.float(),dim=-1).transpose(-2,-1))
            logits = logits*self.log_temperature.float().clamp(-4,4).exp()
            spatial = self.spatial_bias.float()[:,self.relative_index].repeat(1,4,4)
            band = self.band_bias.float().repeat_interleave(p,-2).repeat_interleave(p,-1)
            logits = logits+spatial[None]+band[None]
            if self.audit == "uniform_attention":
                logits = torch.zeros_like(logits)
            allowed = self._allowed(h,w,ph,pw,shift,q.device).repeat(b,1,1)
            attention = logits.masked_fill(~allowed[:,None],-torch.inf).softmax(-1)
            result = (attention @ vt.float()).transpose(1,2).reshape(-1,4*p,self.inner)
            with torch.no_grad():
                bands = torch.arange(4,device=q.device).repeat_interleave(p)
                cross = bands[:,None] != bands[None,:]
                stats = dict(cross_band_mass=(attention*cross[None,None]).sum(-1).mean(),
                    attention_entropy=-(attention*attention.clamp_min(1e-12).log()).sum(-1).mean())
        result = self._unpartition(result,b,ph,pw)
        if shift:
            result = result.roll((shift,shift),(2,3))
        return result[:,:,:h,:w].to(v.dtype),stats

    def forward(self,current,condition):
        if self.audit not in AUDITS:
            raise ValueError(self.audit)
        bands,size = haar_analysis(current.float())
        z = torch.stack(bands,1).permute(0,1,3,4,2)
        if condition.shape != (z.shape[0],4,self.context,z.shape[2],z.shape[3]):
            raise ValueError("Condition must align with the four feature bands")
        if self.audit == "shuffle_condition":
            condition = condition.roll((max(1,z.shape[2]//2),max(1,z.shape[3]//3)),(-2,-1))
        context = self.condition_norm(condition.permute(0,1,3,4,2))
        descriptor = self.norm(z)+self.band_embedding[None,:,None,None]
        q,k = self.qk(torch.cat((descriptor,context),-1)).chunk(2,-1)
        # Signed current-restoration values, NOT FFT magnitude guide values.
        v = torch.stack([layer(z[:,i]) for i,layer in enumerate(self.values)],1)
        first,s0 = self._attend(q,k,v,0)
        shifted,s1 = self._attend(q,k,v,self.window//2)
        recovered = (first+shifted)*.5
        coefficients = torch.stack([layer(recovered[:,i]) for i,layer in enumerate(self.outputs)],1)
        coefficients = coefficients.permute(0,1,4,2,3)
        payload = haar_synthesis(tuple(coefficients.unbind(1)),size)
        if self.audit == "off":
            payload = payload*0
        self.latest_stats = {key:(s0[key]+s1[key]).detach()*.5 for key in s0}
        self.latest_stats["payload_rms"] = payload.detach().float().square().mean().sqrt()
        return payload.to(current.dtype)


class RecoveryFre(nn.Module):
    def __init__(self,old,arm="joint"):
        super().__init__()
        channels = old.para1.numel()
        self.para1 = nn.Parameter(old.para1.detach().clone())
        self.para2 = nn.Parameter(old.para2.detach().clone())
        self.guide = WaveletCondition(24)
        self.core = JointBandWindow(channels,arm=arm)

    def forward(self,image,current):
        condition = self.guide(image,current.shape[-2:])
        payload = self.core(current,condition)
        update,skip = self.para1*payload,self.para2*current
        self.core.latest_stats.update(effective_update_rms=update.detach().float().square().mean().sqrt(),
            skip_writeback_rms=skip.detach().float().square().mean().sqrt())
        return skip+update
