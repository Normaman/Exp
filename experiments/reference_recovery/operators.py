"""Direct spatial aggregation of the pretrained attention's own output values.

The fixed migration schedule replaces the former free, near-zero residual
scale. A self candidate permits rejection of inappropriate external references.
Chunk checkpointing avoids retaining full C x K x H x W value neighbourhoods.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange

from net.model_original import Attention

OFFSETS=((0,0),)+tuple((dy*d,dx*d) for d in (1,2,4)
                       for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx)


def candidate_indices(h,w,start,end,device):
    positions=torch.arange(start,end,device=device)
    y,x=positions//w,positions%w
    offsets=torch.tensor(OFFSETS,device=device)
    yy=y[:,None]+offsets[None,:,0];xx=x[:,None]+offsets[None,:,1]
    valid=(yy>=0)&(yy<h)&(xx>=0)&(xx<w)
    indices=(yy.clamp(0,h-1)*w+xx.clamp(0,w-1)).long()
    return indices,valid


def gather_candidates(value,indices):
    return value.flatten(2)[:,:,indices]  # B,C,Q,K


def mirror_teacher(attention,gradient,step=.5):
    """Detached first-order recovery utility; not an oracle for finite changes.

    Utility compares transferring attention mass from self to each neighbour.
    This is a mirror-descent target derived from reconstruction, not additional
    independent ground-truth correspondence or a second-order loss.
    """
    with torch.no_grad():
        p=attention.detach().float();g=gradient.detach().float()
        utility=g[:,:1]-g
        scale=utility.abs().mean(1,keepdim=True)
        valid=scale>1e-12
        tilt=(utility/scale.clamp_min(1e-12)).tanh()*step
        target=p*tilt.exp()
        return target/target.sum(1,keepdim=True).clamp_min(1e-12),valid[:,0]


def capped_weight(reconstruction,auxiliary,parameters,nominal=.1,cap=.1,reconstruction_gradients=None):
    """Bound auxiliary gradient L2 over routing parameters; no .grad writes.

    Auxiliary inputs are detached upstream, so it affects ONLY these routing
    parameters. The norm bound is not a bound on the AdamW parameter update.
    """
    params=[p for p in parameters if p.requires_grad]
    rec=(torch.autograd.grad(reconstruction,params,retain_graph=True,allow_unused=True)
         if reconstruction_gradients is None else reconstruction_gradients)
    aux=torch.autograd.grad(auxiliary,params,retain_graph=True,allow_unused=True)
    def norm(values):
        pieces=[g.detach().float().square().sum() for g in values if g is not None]
        return torch.stack(pieces).sum().sqrt() if pieces else reconstruction.detach().new_zeros(())
    r,a=norm(rec),norm(aux)
    weight=torch.minimum(r*cap/a.clamp_min(1e-20),r.new_tensor(nominal))
    weight=torch.where((r>0)&(a>0),weight,torch.zeros_like(weight))
    if not torch.isfinite(weight):raise RuntimeError('Nonfinite contribution loss weight')
    return weight.detach(),r,a


class ReferenceAttention(Attention):
    def __init__(self,dim,num_heads,bias,mode,chunk=1024):
        super().__init__(dim,num_heads,bias)
        self.mode,self.chunk=mode,chunk
        self.routing=nn.Sequential(nn.Conv2d(dim,16,1,bias=False),nn.GELU(),
            nn.Conv2d(16,16,3,padding=1,groups=16,bias=False),nn.GELU(),
            nn.Conv2d(16,32,1,bias=False))
        self.self_bias=nn.Parameter(torch.tensor(math.log(4*(len(OFFSETS)-1))))
        self.rgb_strength=nn.Parameter(torch.tensor(0.))
        self.feature_strength=nn.Parameter(torch.tensor(0.))
        if mode=='structure':
            self.rgb_strength.requires_grad_(False);self.feature_strength.requires_grad_(False)
        self.register_buffer('mix_progress',torch.zeros(()))
        self.register_buffer('max_mix',torch.tensor(.25))
        self._progress,self._max_mix=0.,.25
        self.capture=False;self.cache=None
        self.audit_mode='native'

    def set_progress(self,progress,max_mix=None):
        if not 0<=progress<=1:raise ValueError('Invalid reference migration progress')
        if max_mix is not None:
            if not 0<max_mix<=1:raise ValueError('Invalid max mix')
            self._max_mix=float(torch.tensor(max_mix,dtype=self.max_mix.dtype))
            self.max_mix.fill_(self._max_mix)
        self._progress=float(torch.tensor(progress,dtype=self.mix_progress.dtype))
        self.mix_progress.fill_(self._progress)

    def _load_from_state_dict(self,state,prefix,*args):
        for name in ('mix_progress','max_mix'):
            value=state.get(prefix+name)
            if value is not None and (value.shape!=torch.Size([]) or not torch.isfinite(value) or not 0<=float(value)<=1):
                raise RuntimeError('Invalid saved reference schedule')
        super()._load_from_state_dict(state,prefix,*args)
        self._progress,self._max_mix=float(self.mix_progress),float(self.max_mix)

    def _scores(self,q,k,tone,compatibility,start,end):
        h,w=q.shape[-2:];indices,valid=candidate_indices(h,w,start,end,q.device)
        with torch.autocast(device_type=q.device.type,enabled=False):
            query=q.float().flatten(2)[:,:,start:end].unsqueeze(-1)
            keys=gather_candidates(k.float(),indices)
            logits=(query*keys).sum(1)*5.
            if self.mode!='structure':
                color=tone.float().flatten(2)[:,:,start:end].unsqueeze(-1)
                rgb_distance=(gather_candidates(tone.float(),indices)-color).square().mean(1)/.1**2
                feature=compatibility.float().flatten(2)[:,:,start:end].unsqueeze(-1)
                feature_distance=(gather_candidates(compatibility.float(),indices)-feature).square().mean(1)
                logits=logits-F.softplus(self.rgb_strength)*rgb_distance-F.softplus(self.feature_strength)*feature_distance
            bias=F.one_hot(torch.zeros(end-start,dtype=torch.long,device=q.device),len(OFFSETS)).float()
            logits=logits+self.self_bias.clamp(-4,8)*bias[None]
            return logits.masked_fill(~valid[None],-1e4)

    def scores(self,x,tone,value):
        q,k=self.routing(x).float().chunk(2,1)
        q,k=F.normalize(q,dim=1,eps=1e-6),F.normalize(k,dim=1,eps=1e-6)
        with torch.autocast(device_type=x.device.type,enabled=False):
            v=value.float()
            scale=v.square().mean((1,2,3),keepdim=True).sqrt().detach().clamp_min(1e-6)
            compatibility=torch.cat((v.mean(1,keepdim=True),(v.square().mean(1,keepdim=True)+1e-8).sqrt()),1)/scale
        n=x.shape[-2]*x.shape[-1];pieces=[]
        for start in range(0,n,self.chunk):
            end=min(start+self.chunk,n)
            def function(q,k,tone,compatibility,start=start,end=end):
                return self._scores(q,k,tone,compatibility,start,end)
            if self.training and torch.is_grad_enabled():
                part=checkpoint(function,q,k,tone,compatibility,use_reentrant=False,preserve_rng_state=False)
            else:part=function(q,k,tone,compatibility)
            pieces.append(part)
        return torch.cat(pieces,1).transpose(1,2).reshape(x.shape[0],len(OFFSETS),*x.shape[-2:])

    def _aggregate(self,value,weights,start,end):
        h,w=value.shape[-2:];indices,_=candidate_indices(h,w,start,end,value.device)
        neighbours=gather_candidates(value,indices)
        attention=weights.flatten(2)[:,:,start:end].transpose(1,2)
        return (neighbours*attention[:,None].to(value.dtype)).sum(-1)

    def aggregate(self,value,weights):
        n=value.shape[-2]*value.shape[-1];pieces=[]
        for start in range(0,n,self.chunk):
            end=min(start+self.chunk,n)
            def function(value,weights,start=start,end=end):return self._aggregate(value,weights,start,end)
            if self.training and torch.is_grad_enabled():
                part=checkpoint(function,value,weights,use_reentrant=False,preserve_rng_state=False)
            else:part=function(value,weights)
            pieces.append(part)
        return torch.cat(pieces,2).reshape_as(value)

    def forward(self,x,observation=None):
        beta=self._progress*self._max_mix
        if beta==0 or self.audit_mode=='bypass':return super().forward(x)
        if observation is None:raise ValueError('Reference attention needs the degraded observation')
        b,_,h,w=x.shape
        q,k,v=self.qkv_dwconv(self.qkv(x)).chunk(3,1)
        q,k,v=[rearrange(t,'b (head c) h w -> b head c (h w)',head=self.num_heads) for t in (q,k,v)]
        q,k=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
        channel=((q@k.transpose(-2,-1))*self.temperature).softmax(-1)@v
        channel=rearrange(channel,'b head c (h w) -> b (head c) h w',h=h,w=w)
        tone=F.interpolate(observation,size=(h,w),mode='bilinear',align_corners=False)
        tone=F.avg_pool2d(F.pad(tone,(2,2,2,2),mode='replicate'),5,1)
        log_prob=self.scores(x,tone,channel).log_softmax(1)
        attention=log_prob.exp()
        if self.audit_mode=='uniform':
            attention=torch.ones_like(attention)
            for start in range(0,h*w,self.chunk):
                end=min(start+self.chunk,h*w);_,valid=candidate_indices(h,w,start,end,x.device)
                attention.flatten(2)[:,:,start:end]=valid.T[None].to(attention.dtype)
            attention=attention/attention.sum(1,keepdim=True)
        elif self.audit_mode=='shuffle':
            # Roll all queries; then remask boundary candidates and renormalize.
            attention=attention.roll((h//2,w//2),dims=(-2,-1))
            for start in range(0,h*w,self.chunk):
                end=min(start+self.chunk,h*w);_,valid=candidate_indices(h,w,start,end,x.device)
                attention.flatten(2)[:,:,start:end]*=valid.T[None]
            attention=attention/attention.sum(1,keepdim=True).clamp_min(1e-12)
        elif self.audit_mode!='native':raise ValueError(self.audit_mode)
        aggregated=self.aggregate(channel,attention)
        mixed=channel+beta*(aggregated-channel)
        if self.capture:
            self.cache=dict(attention=attention,x=x.detach(),tone=tone.detach(),value=channel.detach(),
                self_probability=attention[:,0].detach().mean(),
                relative_change=(mixed-channel).detach().float().norm()/channel.detach().float().norm().clamp_min(1e-12))
        return self.project_out(mixed)
