"""Spatial token aggregation using QuReC-style local/global joint softmax.

This is an adaptation: frequency-conditioned Q/K replace text prototypes.
All band features have been transformed back into aligned HxW feature maps.
"""
import torch
from torch import nn
import torch.nn.functional as F
from experiments.qurec_main.operators import QueryLocalGlobal,local_patches


def roll_spatial(value):
    return torch.roll(value,(max(1,value.shape[-2]//2),max(1,value.shape[-1]//2)),(-2,-1))


class PairAttention(QueryLocalGlobal):
    """Q from query, K from reference, V strictly from value; spatial axes."""
    def __init__(self,channels,heads):
        super().__init__(channels,heads,'calibrated')
        self.last_masses=None

    def _geometry(self,*args):
        # Full sanity validation runs before the first train batch. Cached
        # coordinates must be normal tensors even when first built in inference
        # mode, otherwise the checkpointed train-time CPB MLP cannot save them.
        with torch.inference_mode(False):return super()._geometry(*args)

    def forward(self,query,reference,value,uniform=False):
        if query.shape!=reference.shape or query.shape!=value.shape:raise ValueError('Aligned Q/K/V maps required')
        batch,channels,height,width=query.shape;count=height*width;heads=self.num_heads;dim=self.head_dim
        ph,pw=min(7,max(1,height//2)),min(7,max(1,width//2));global_count=ph*pw
        tokens=lambda x:x.flatten(2).transpose(1,2)
        q=F.normalize(self.q(tokens(query)).reshape(batch,count,heads,dim).permute(0,2,1,3).float(),dim=-1)
        k=self.kv(tokens(reference))[...,:channels].reshape(batch,count,heads,dim).permute(0,2,1,3)
        v=self.kv(tokens(value))[...,channels:].reshape(batch,count,heads,dim).permute(0,2,1,3)
        kp=local_patches(F.normalize(k.float(),dim=-1),height,width,3)
        vp=local_patches(v,height,width,3)
        valid=F.unfold(query.new_ones(1,1,height,width),3,padding=1).transpose(1,2).bool()[None]
        length=F.avg_pool2d(query.new_ones(1,1,height,width)*9,3,1,1).flatten().float()[:,None]
        scaled=(q+self.query_embedding.float()[None])*F.softplus(self.temperature.float())[None]*torch.log(length+global_count)[None,None]
        pool=lambda x:self.norm(tokens(F.adaptive_avg_pool2d(self.act(self.sr(x)),(ph,pw))))
        kg=self.kv(pool(reference))[...,:channels].reshape(batch,global_count,heads,dim).permute(0,2,1,3)
        vg=self.kv(pool(value))[...,channels:].reshape(batch,global_count,heads,dim).permute(0,2,1,3)
        bias=self._global_bias(height,width,ph,pw,query.device)
        with torch.autocast(device_type=query.device.type,enabled=False):
            local_logits=(scaled[:,:,:,None]*kp).sum(-1)+self.relative_pos_bias_local.float()[None,:,None]
            global_logits=scaled@F.normalize(kg.float(),dim=-1).transpose(-1,-2)+bias.float()[None]
            if uniform:
                local_logits=torch.zeros_like(local_logits);global_logits=torch.zeros_like(global_logits)
            local_logits=local_logits.masked_fill(~valid,float('-inf'))
            weights=torch.cat((local_logits,global_logits),-1).softmax(-1)
            local,global_=weights.split((9,global_count),-1)
            if not uniform:local,global_=self._calibrate(local,global_,q,ph,pw)
        local_value=torch.einsum('bhnl,bhnld->bhnd',local.to(vp.dtype),vp)
        global_value=global_.to(vg.dtype)@vg
        response=(local_value+global_value).transpose(1,2).reshape(batch,count,channels)
        if self.capture:self.last_masses=(local.detach().sum(-1).mean(),global_.detach().sum(-1).mean())
        return self.proj(response).transpose(1,2).reshape(batch,channels,height,width)


class JointQKFusion(nn.Module):
    """Joint S/L/H matching, shared frequency-refined V; no text or labels."""
    def __init__(self,channels,heads,spatial_control=False):
        super().__init__();self.spatial_control=spatial_control
        self.condition=nn.Sequential(nn.Conv2d(3*channels,channels,1),nn.GELU(),
            nn.Conv2d(channels,channels,3,padding=1,groups=channels),nn.GELU())
        self.norm=nn.LayerNorm(channels)
        self.aggregate=PairAttention(channels,heads)
        # The new response replaces the old aggregation after a finite bridge.
        nn.init.zeros_(self.aggregate.proj.weight);nn.init.zeros_(self.aggregate.proj.bias)

    def forward(self,spatial,low,high,frequency,mode='native'):
        if self.spatial_control or mode=='spatial_qk':low=high=spatial
        elif mode=='shuffle_condition':low,high=roll_spatial(low),roll_spatial(high)
        condition=self.condition(torch.cat((spatial,low,high),1))
        condition=self.norm(condition.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(spatial)
        # Changing the matching condition must not silently change V.
        return self.aggregate(condition,condition,frequency,uniform=mode=='uniform_attention')


class DualStreamFusion(nn.Module):
    """Independent spatial and pretrained frequency streams, reciprocal exchange."""
    def __init__(self,channels,heads):
        super().__init__()
        self.spatial=nn.Sequential(nn.Conv2d(channels,channels,1),nn.GELU(),
            nn.Conv2d(channels,channels,3,padding=1,groups=channels),nn.GELU(),nn.Conv2d(channels,channels,1))
        self.frequency_to_spatial=PairAttention(channels,heads)
        self.spatial_to_frequency=PairAttention(channels,heads)
        self.fuse=nn.Conv2d(2*channels,channels,1)
        nn.init.zeros_(self.fuse.weight);nn.init.zeros_(self.fuse.bias)

    def forward(self,spatial,low,high,frequency,mode='native'):
        s=spatial+self.spatial(spatial);f=frequency
        if mode!='no_exchange':
            reference_f=roll_spatial(f) if mode=='shuffle_exchange' else f
            reference_s=roll_spatial(s) if mode=='shuffle_exchange' else s
            # Both updates read the same pre-exchange states, not updated s.
            ds=self.frequency_to_spatial(s,reference_f,reference_f)
            df=self.spatial_to_frequency(f,reference_s,reference_s)
            s,f=s+ds,f+df
        if mode=='spatial_branch_only':f=torch.zeros_like(f)
        elif mode=='frequency_branch_only':s=torch.zeros_like(s)
        return self.fuse(torch.cat((s,f),1))
