"""Local-global spatial attention adapted from the user-provided QuReC source.

The local CUDA kernels are replaced by differentiable PyTorch operations.
The global grid is capped for native-resolution evaluation on the 8GB GPU.
"""
from collections import OrderedDict
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@torch.no_grad()
def position_geometry(height,width,ph,pw,device):
    y=torch.arange(height,device=device,dtype=torch.float32)
    x=torch.arange(width,device=device,dtype=torch.float32)
    ky=F.adaptive_avg_pool1d(y[None,None],ph).flatten()
    kx=F.adaptive_avg_pool1d(x[None,None],pw).flatten()
    dy=(y[:,None]-ky[None])/max(height-1,1)*8
    dx=(x[:,None]-kx[None])/max(width-1,1)*8
    uy,iy=torch.unique(dy,sorted=True,return_inverse=True)
    ux,ix=torch.unique(dx,sorted=True,return_inverse=True)
    index=(iy.reshape(height,1,ph,1)*len(ux)+ix.reshape(1,width,1,pw)).reshape(height*width,ph*pw)
    coords=torch.stack(torch.meshgrid(uy,ux,indexing='ij'),-1).reshape(-1,2)
    coords=coords.sign()*torch.log2(coords.abs()+1)/math.log2(8)
    return index,coords


def local_patches(value,height,width,kernel):
    batch,heads,count,dim=value.shape
    image=value.transpose(-1,-2).reshape(batch,heads*dim,height,width)
    return F.unfold(image,kernel,padding=kernel//2).reshape(batch,heads,dim,kernel*kernel,count).permute(0,1,4,3,2)


class QueryLocalGlobal(nn.Module):
    def __init__(self,channels,heads,mode,prototype_bank=None,global_cap=7,position_chunk=2048):
        super().__init__()
        if mode not in ('lg','calibrated','guided') or channels%heads or global_cap<1:raise ValueError(mode)
        self.mode=mode;self.dim=channels;self.num_heads=heads;self.head_dim=channels//heads
        self.window_size=3;self.local_len=9;self.sr_ratio=2;self.global_cap=global_cap
        self.position_chunk=position_chunk;self.gate_eps=1e-6
        self.q=nn.Linear(channels,channels,bias=True)
        self.kv=nn.Linear(channels,2*channels,bias=True)
        self.proj=nn.Linear(channels,channels)
        self.query_embedding=nn.Parameter(torch.empty(heads,1,self.head_dim))
        nn.init.trunc_normal_(self.query_embedding,std=.02)
        self.temperature=nn.Parameter(torch.full((heads,1,1),math.log(math.expm1(1/.24))))
        self.sr=nn.Conv2d(channels,channels,1)
        self.norm=nn.LayerNorm(channels);self.act=nn.GELU()
        self.cpb_fc1=nn.Linear(2,512);self.cpb_act=nn.ReLU();self.cpb_fc2=nn.Linear(512,heads)
        self.relative_pos_bias_local=nn.Parameter(torch.empty(heads,9));nn.init.trunc_normal_(self.relative_pos_bias_local,std=.0004)
        if mode!='lg':
            self.learnable_tokens_local=nn.Parameter(torch.empty(heads,self.head_dim,9));nn.init.trunc_normal_(self.learnable_tokens_local,std=.02)
            self.learnable_bias_local=nn.Parameter(torch.zeros(heads,1,9))
            self.learnable_tokens_global=nn.Parameter(torch.empty(heads,self.head_dim,7,7));nn.init.trunc_normal_(self.learnable_tokens_global,std=.02)
            self.learnable_bias_global=nn.Parameter(torch.zeros(heads,1,7,7))
            self.local_gate_alpha=nn.Parameter(torch.zeros(heads,1,1))
            self.global_gate_alpha=nn.Parameter(torch.zeros(heads,1,1))
        if mode=='guided':
            if prototype_bank is None or prototype_bank.shape!=(5,512):raise ValueError('Five frozen CLIP512 prototypes required')
            self.register_buffer('degradation_prototypes',F.normalize(prototype_bank.detach().float(),dim=-1))
            self.router_proj=nn.Linear(channels,512)
            self.routing_logit_scale=nn.Parameter(torch.tensor(math.log(1/.07)))
            self.prompt_proj=nn.Sequential(nn.Linear(512,channels),nn.LayerNorm(channels),nn.LeakyReLU(.2),nn.Linear(channels,channels))
        self.audit_mode='native';self.capture=False;self.cache=None;self.last_probabilities=None
        self._positions=OrderedDict()

    def _apply(self,fn,recurse=True):
        self._positions.clear()
        return super()._apply(fn,recurse=recurse)

    def _geometry(self,height,width,ph,pw,device):
        key=(height,width,ph,pw,str(device))
        if key not in self._positions:
            self._positions[key]=position_geometry(height,width,ph,pw,device)
            while len(self._positions)>2:self._positions.popitem(last=False)
        self._positions.move_to_end(key)
        return self._positions[key]

    def _position_mlp(self,coords):return self.cpb_fc2(self.cpb_act(self.cpb_fc1(coords)))

    def _global_bias(self,height,width,ph,pw,device):
        index,coords=self._geometry(height,width,ph,pw,device)
        chunks=[]
        for part in coords.split(self.position_chunk):
            chunks.append(checkpoint(self._position_mlp,part,use_reentrant=False)
                          if self.training and torch.is_grad_enabled() else self._position_mlp(part))
        values=torch.cat(chunks).transpose(0,1)
        return values[:,index.reshape(-1)].reshape(self.num_heads,height*width,ph*pw)

    def _prompt(self,tokens,height,width):
        if self.mode!='guided':return None,None
        with torch.autocast(device_type=tokens.device.type,enabled=False):
            features=F.normalize(self.router_proj(tokens.float()),dim=-1)
            prototypes=F.normalize(self.degradation_prototypes.float(),dim=-1)
            logits=(features@prototypes.t())*self.routing_logit_scale.float().exp().clamp(max=100)
            probabilities=logits.softmax(-1)
        weights=torch.full_like(probabilities,1/5) if self.audit_mode=='uniform_prompt' else probabilities
        prompt=self.prompt_proj(weights.to(tokens.dtype)@self.degradation_prototypes.to(tokens.dtype))
        prompt=F.normalize(prompt.reshape(tokens.shape[0],height*width,self.num_heads,self.head_dim).permute(0,2,1,3).float(),dim=-1)
        if self.audit_mode=='shuffle_prompt':
            prompt=prompt.reshape(tokens.shape[0],self.num_heads,height,width,self.head_dim)
            prompt=torch.roll(prompt,(max(1,height//2),max(1,width//2)),(2,3)).flatten(2,3)
        return (None if self.audit_mode=='no_prompt' else prompt),probabilities

    def _calibrate(self,local,global_,base_query,ph,pw):
        if self.mode=='lg' or self.audit_mode=='no_calibration':return local,global_
        local_memory=base_query@self.learnable_tokens_local.float()+self.learnable_bias_local.float()[None]
        memory=F.interpolate(self.learnable_tokens_global.float(),(ph,pw),mode='bilinear',align_corners=False).flatten(2)
        bias=F.interpolate(self.learnable_bias_global.float(),(ph,pw),mode='bilinear',align_corners=False).flatten(2)
        global_memory=base_query@memory+bias[None]
        gl=1+self.local_gate_alpha.float().tanh()[None]*local_memory.tanh()
        gg=1+self.global_gate_alpha.float().tanh()[None]*global_memory.tanh()
        local,global_=local*gl,global_*gg
        denominator=local.sum(-1,keepdim=True)+global_.sum(-1,keepdim=True)+self.gate_eps
        return local/denominator,global_/denominator

    def forward(self,image):
        batch,channels,height,width=image.shape;count=height*width;heads=self.num_heads;dim=self.head_dim
        ph,pw=min(self.global_cap,max(1,height//2)),min(self.global_cap,max(1,width//2));pooled_count=ph*pw
        tokens=image.flatten(2).transpose(1,2)
        q=F.normalize(self.q(tokens).reshape(batch,count,heads,dim).permute(0,2,1,3).float(),dim=-1)
        prompt,probabilities=self._prompt(tokens,height,width)
        prior=self.query_embedding.float()[None]
        if prompt is not None:prior=prior+prompt
        valid=F.unfold(image.new_ones(1,1,height,width),3,padding=1).transpose(1,2).bool()[None]
        length=F.avg_pool2d(image.new_ones(1,1,height,width)*9,3,1,1).flatten().float()[:,None]
        scaled=(q+prior)*F.softplus(self.temperature.float())[None]*torch.log(length+pooled_count)[None,None]
        k,v=self.kv(tokens).reshape(batch,count,2*heads,dim).permute(0,2,1,3).chunk(2,1)
        kp=local_patches(F.normalize(k.float(),dim=-1),height,width,3)
        vp=local_patches(v,height,width,3)
        with torch.autocast(device_type=image.device.type,enabled=False):
            local_logits=(scaled[:,:,:,None]*kp).sum(-1)+self.relative_pos_bias_local.float()[None,:,None]
            local_logits=local_logits.masked_fill(~valid,float('-inf'))
        pooled=F.adaptive_avg_pool2d(self.act(self.sr(image)),(ph,pw)).flatten(2).transpose(1,2)
        pooled=self.norm(pooled)
        kg,vg=self.kv(pooled).reshape(batch,pooled_count,2*heads,dim).permute(0,2,1,3).chunk(2,1)
        bias=self._global_bias(height,width,ph,pw,image.device)
        with torch.autocast(device_type=image.device.type,enabled=False):
            global_logits=scaled@F.normalize(kg.float(),dim=-1).transpose(-1,-2)+bias.float()[None]
            if self.audit_mode=='local_only':global_logits=global_logits.fill_(float('-inf'))
            elif self.audit_mode=='global_only':local_logits=local_logits.fill_(float('-inf'))
            weights=torch.cat((local_logits,global_logits),-1).softmax(-1)
            local,global_=weights.split((9,pooled_count),-1)
            local,global_=self._calibrate(local,global_,q,ph,pw)
        local_response=torch.einsum('bhnl,bhnld->bhnd',local.to(vp.dtype),vp)
        global_response=global_.to(vg.dtype)@vg
        response=(local_response+global_response).transpose(1,2).reshape(batch,count,channels)
        output=self.proj(response).transpose(1,2).reshape(batch,channels,height,width)
        if self.capture:
            rms=lambda x:x.detach().float().square().mean().sqrt()
            self.cache=dict(local_mass=local.detach().sum(-1).mean(),global_mass=global_.detach().sum(-1).mean(),
                            response_rms=rms(output),response_relative_to_input=rms(output)/rms(image).clamp_min(1e-8))
            self.last_probabilities=probabilities
        return output


class ReplacementAttention(nn.Module):
    """Finite bridge, followed by exclusive use of the new attention response."""
    def __init__(self,legacy,mode,prototype_bank=None):
        super().__init__()
        self.legacy=legacy
        self.legacy.requires_grad_(False)
        self.replacement=QueryLocalGlobal(legacy.qkv.in_channels,legacy.num_heads,mode,prototype_bank)
        self.register_buffer('replacement_progress',torch.tensor(0.))
        self._progress=0.;self.capture=False;self.cache=None;self.probabilities=None;self.audit_mode='native'

    def set_progress(self,progress):
        self._progress=float(progress);self.replacement_progress.fill_(progress)

    def forward(self,x):
        if self.audit_mode=='legacy':return self.legacy(x)
        if self._progress==0 and not self.capture:return self.legacy(x)
        core=self.replacement;core.audit_mode=self.audit_mode;core.capture=self.capture
        core.cache=None;core.last_probabilities=None
        try:
            new=core(x)
            result=new if self._progress==1 else (1-self._progress)*self.legacy(x)+self._progress*new
            if self.capture:
                self.cache=core.cache;self.probabilities=core.last_probabilities
            return result
        finally:core.capture=False;core.cache=None;core.last_probabilities=None
