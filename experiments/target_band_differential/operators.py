"""Target-specific signed local transport of calibrated Haar differences.

No global pool cutoff, RGB logit bias, original Fre, expert routing, or
independent high-band restorer. A mean-only LL readout preserves the ability
to correct illumination; all other payloads pass the local transport.
"""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.local_band_transfer_v2.operators import haar_analysis,haar_synthesis

ARMS=("raw","uncalibrated","positive","proposal")
AUDITS=("native","no_cross","uniform_kernel","positive_kernel","raw_values",
        "no_calibration","shuffle_kernel","shared_query","no_ll_source","no_dc","dc_only","off")


def local_moments(value,width=5,eps=1e-3):
    """B,band,C,H,W; per-source local mean and channel-shared spatial scale.

    Detached statistics prevent changing the scale estimator through the
    division/rescaling gradient. Values themselves remain differentiable.
    """
    b,bands,c,h,w=value.shape
    with torch.no_grad():
        x=value.detach().float().reshape(b*bands,c,h,w)
        mean=F.avg_pool2d(x,width,stride=1,padding=width//2,count_include_pad=False)
        second=F.avg_pool2d(x.square(),width,stride=1,padding=width//2,count_include_pad=False)
        scale=(second-mean.square()).clamp_min(0).mean(1,keepdim=True).add(eps**2).sqrt()
    return mean.reshape(b,bands,c,h,w),scale.reshape(b,bands,1,h,w)


class DifferentialTransport(nn.Module):
    def __init__(self,channels,heads=4,kernel_size=3,arm="proposal"):
        super().__init__()
        if arm not in ARMS or channels%heads or kernel_size<3 or kernel_size%2!=1:
            raise ValueError("Invalid target-band transport dimensions/arm")
        self.channels,self.value_width,self.heads=channels,channels,heads
        self.inner=max(2*heads,(max(heads,channels//2)//heads)*heads)
        self.arm,self.kernel_size=arm,kernel_size
        radius=kernel_size//2
        self.offsets=tuple((dy,dx) for dy in range(-radius,radius+1) for dx in range(-radius,radius+1))
        self.norm=nn.LayerNorm(channels)
        self.band_embedding=nn.Parameter(torch.empty(4,channels))
        nn.init.normal_(self.band_embedding,std=.02)
        self.matching=nn.Sequential(nn.Conv2d(channels,self.inner,1,bias=False),
            nn.Conv2d(self.inner,self.inner,3,padding=1,groups=self.inner),nn.GELU(),
            nn.Conv2d(self.inner,self.inner,3,padding=1,groups=self.inner),nn.GELU())
        self.queries=nn.ModuleList(nn.Conv2d(self.inner,self.inner,1,bias=False) for _ in range(4))
        self.keys=nn.ModuleList(nn.Conv2d(self.inner,self.inner,1,bias=False) for _ in range(4))
        self.values=nn.ModuleList(nn.Conv2d(channels,channels,1,bias=False) for _ in range(4))
        self.outputs=nn.ModuleList(nn.Conv2d(channels,channels,1,bias=False) for _ in range(4))
        self.log_temperature=nn.Parameter(torch.full((4,1,heads,1,1,1),.69314718056))
        self.kernel_bias=nn.Parameter(torch.zeros(4,4,heads,len(self.offsets),1,1))
        # Mean-only LL correction, not a high-frequency restoration bypass.
        self.dc_head=nn.Conv2d(channels,channels,1)
        for layer in (*self.outputs,self.dc_head):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:nn.init.zeros_(layer.bias)
        self.audit,self.latest_stats="native",{}

    def neighbor(self,value,dy,dx):
        b,bands,heads,c,h,w=value.shape
        r=self.kernel_size//2
        padded=F.pad(value.reshape(b,bands*heads*c,h,w),(r,r,r,r),mode="replicate")
        return padded[:,:,r+dy:r+dy+h,r+dx:r+dx+w].reshape(b,bands,heads,c,h,w)

    def allowed(self,h,w,device):
        y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing="ij")
        masks=[(y+dy>=0)&(y+dy<h)&(x+dx>=0)&(x+dx<w)&((dy!=0) or (dx!=0)) for dy,dx in self.offsets]
        valid=torch.stack(masks).reshape(1,1,1,1,len(self.offsets),h,w).expand(1,4,4,self.heads,-1,-1,-1)
        if self.audit=="no_cross":
            valid=valid & torch.eye(4,device=device,dtype=torch.bool)[None,:,:,None,None,None,None]
        if self.audit=="no_ll_source":
            valid=valid.clone();valid[:,:,0]=False
        return valid

    def normalize_weights(self,logits,allowed):
        if self.audit=="uniform_kernel":
            weights=allowed.to(logits.dtype).expand_as(logits)
        elif self.arm=="positive" or self.audit=="positive_kernel":
            weights=logits.clamp(-8,8).exp()*allowed
        else:
            weights=logits.tanh()*allowed
        return weights/weights.abs().sum((2,4),keepdim=True).clamp_min(1e-6)

    def forward(self,current):
        if self.audit not in AUDITS:raise ValueError(self.audit)
        bands,size=haar_analysis(current.float())
        z=torch.stack(bands,1)
        b,_,c,h,w=z.shape
        descriptor=self.norm(z.permute(0,1,3,4,2))+self.band_embedding[None,:,None,None]
        local=self.matching(descriptor.permute(0,1,4,2,3).reshape(b*4,c,h,w))
        local=local.reshape(b,4,self.inner,h,w)
        q=torch.stack([layer(local[:,i]) for i,layer in enumerate(self.queries)],1).float()
        k=torch.stack([layer(local[:,i]) for i,layer in enumerate(self.keys)],1).float()
        q=F.normalize(q.reshape(b,4,self.heads,self.inner//self.heads,h,w),dim=3)
        k=F.normalize(k.reshape(b,4,self.heads,self.inner//self.heads,h,w),dim=3)
        if self.audit=="shared_query":q=q.mean(1,keepdim=True).expand_as(q)
        # All transported values keep the FULL channel dimension.
        v=torch.stack([layer(z[:,i]) for i,layer in enumerate(self.values)],1).float()
        value_mean,source_scale=local_moments(v)
        _,target_scale=local_moments(z)
        source_scale=source_scale.unsqueeze(2)
        target_scale=target_scale.unsqueeze(2)
        v=v.reshape(b,4,self.heads,c//self.heads,h,w)
        value_mean=value_mean.reshape_as(v)
        with torch.autocast(device_type=current.device.type,enabled=False):
            scores=[]
            for dy,dx in self.offsets:
                scores.append(torch.einsum('bthdij,bshdij->btshij',q,self.neighbor(k,dy,dx)))
            logits=torch.stack(scores,4)*self.log_temperature.clamp(-4,4).exp()[None]+self.kernel_bias[None]
            if self.audit=="shuffle_kernel":
                logits=logits.roll((max(1,h//2),max(1,w//3)),(-2,-1))
            weights=self.normalize_weights(logits,self.allowed(h,w,current.device))
            use_calibration=self.arm!="uncalibrated" and self.audit!="no_calibration"
            use_difference=self.arm!="raw" and self.audit!="raw_values"
            message=torch.zeros(b,4,self.heads,c//self.heads,h,w,device=current.device)
            from_ll=torch.zeros_like(message)
            for offset,(dy,dx) in enumerate(self.offsets):
                neighbor=self.neighbor(v,dy,dx)
                # raw control still separates local means; it differs ONLY
                # in transporting centered values instead of pair differences.
                delta=neighbor-v if use_difference else neighbor-value_mean
                if use_calibration:delta=delta/source_scale
                coefficient=weights[:,:,:,:,offset]
                message=message+torch.einsum('btshij,bshdij->bthdij',coefficient,delta)
                from_ll=from_ll+coefficient[:,:,0,:,None]*delta[:,None,0]
            if use_calibration:
                message=message*target_scale;from_ll=from_ll*target_scale
            if self.audit=="dc_only":message=message*0
            transported=message.reshape(b,4,c,h,w)
            updates=torch.stack([layer(transported[:,i]) for i,layer in enumerate(self.outputs)],1)
            # Mean statistics used by the actual DC readout keep their gradient;
            # only the magnitude calibration estimator is stop-gradient.
            dc_mean=F.avg_pool2d(z[:,0],5,stride=1,padding=2,count_include_pad=False)
            dc=self.dc_head(dc_mean)
            if self.audit=="no_dc":dc=dc*0
            # Functional assembly avoids changing any saved feature tensor.
            updates=torch.cat(((updates[:,0]+dc)[:,None],updates[:,1:]),1)
            payload=haar_synthesis(tuple(updates.unbind(1)),size)
            if self.audit=="off":payload=payload*0
            with torch.no_grad():
                cross=~torch.eye(4,device=current.device,dtype=torch.bool)[None,:,:,None,None,None,None]
                valid=self.allowed(h,w,current.device).expand_as(weights)
                self.latest_stats=dict(
                    cross_band_abs_weight=(weights.abs()*cross).sum((2,4)).mean(),
                    negative_weight_fraction=((weights<0)&valid).sum()/valid.sum().clamp_min(1),
                    target_kernel_difference=(weights-weights.mean(1,keepdim=True)).abs().mean(),
                    source_ll_message_rms=from_ll.square().mean().sqrt(),
                    all_message_rms=message.square().mean().sqrt(),
                    low_band_update_rms=updates[:,0].square().mean().sqrt(),
                    detail_band_update_rms=updates[:,1:].square().mean().sqrt(),
                    dc_update_rms=dc.square().mean().sqrt(),
                    source_scale_min=source_scale.min(),source_scale_mean=source_scale.mean(),
                    payload_rms=payload.square().mean().sqrt())
        return payload.to(current.dtype)


class RecoveryFre(nn.Module):
    def __init__(self,old,arm="proposal"):
        super().__init__()
        self.para1=nn.Parameter(old.para1.detach().clone())
        self.para2=nn.Parameter(old.para2.detach().clone())
        self.core=DifferentialTransport(old.para1.numel(),arm=arm)

    def forward(self,image,current):
        # image remains part of the original interface; no separate RGB bias.
        payload=self.core(current)
        update,skip=self.para1*payload,self.para2*current
        self.core.latest_stats.update(effective_update_rms=update.detach().float().square().mean().sqrt(),
            skip_writeback_rms=skip.detach().float().square().mean().sqrt())
        return skip+update
