import torch
from torch import nn
import torch.nn.functional as F

from net.model_frequency_expert_ablation import AdaIR as OfficialCarrier
from net.model_original import FreRefine
from experiments.structure_matching.operators import LocalCorrection

ARMS=('control','conv','aggregate')
VERSION=1
MARKERS=('_fre3_local_aggregate_arm','_fre3_local_aggregate_version')
LOCAL_PREFIX='fre3.frequency_refine.local.'
AGG_PREFIX='fre3.frequency_refine.local_aggregate.'


class ConditionalLocalAggregation(nn.Module):
    """Per-position low-frequency-conditioned gating and local Q/K/V aggregation."""
    def __init__(self,channels,width=16,window=3):
        super().__init__()
        if window<3 or window%2==0:raise ValueError('window must be odd and >= 3')
        self.window=window
        self.condition=nn.Sequential(nn.Conv2d(channels*2,width,1,bias=False),nn.GELU(),
            nn.Conv2d(width,width,3,padding=1,groups=width,bias=False),nn.GELU())
        self.q=nn.Conv2d(width,width,1,bias=False)
        self.k=nn.Conv2d(width,width,1,bias=False)
        self.v=nn.Conv2d(channels,width,1,bias=False)
        self.gate_delta=nn.Conv2d(width,channels,1,bias=True)
        self.aggregate_out=nn.Conv2d(width,channels,1,bias=False)
        nn.init.zeros_(self.gate_delta.weight)
        nn.init.zeros_(self.gate_delta.bias)
        # Preserve the pretrained mapping at initialization; gamma gets gradient
        # immediately. The output projection is intentionally not also zeroed.
        self.gamma=nn.Parameter(torch.zeros(()))

    def forward(self,low,high,global_gate):
        b,_,h,w=high.shape
        cond=self.condition(torch.cat((low,high),1))
        # Bounded spatial residual around the official channel gate; exactly equal
        # to that gate at initialization, yet allowed to differ from pixel to pixel.
        delta=torch.tanh(self.gate_delta(cond))
        local_gate=global_gate+global_gate*(1-global_gate)*delta

        value=self.v(high)
        q=F.normalize(self.q(cond).float(),dim=1,eps=1e-6)
        k=F.normalize(self.k(cond).float(),dim=1,eps=1e-6)
        win=self.window
        keys=F.unfold(k,win,padding=win//2).view(b,k.shape[1],win*win,h,w)
        values=F.unfold(value,win,padding=win//2).view(b,value.shape[1],win*win,h,w)
        valid=F.unfold(high.new_ones((b,1,h,w)),win,padding=win//2).view(b,win*win,h,w)>0
        logits=(q.unsqueeze(2)*keys).sum(1)*(q.shape[1]**-.5)
        weights=logits.masked_fill(~valid,-1e4).softmax(1).to(values.dtype)
        aggregated=(weights.unsqueeze(1)*values).sum(2)
        return high*local_gate+self.gamma*self.aggregate_out(aggregated)


class ConvFreRefine(FreRefine):
    def __init__(self,dim):
        super().__init__(dim)
        self.local=LocalCorrection(dim,'conv')

    def forward(self,low,high):
        spatial=self.SpatialGate(high)
        channel=self.ChannelGate(low)
        revised=self.local(low,high,high*channel)
        return self.proj(low*spatial+revised)


class AggregateFreRefine(FreRefine):
    def __init__(self,dim):
        super().__init__(dim)
        self.local_aggregate=ConditionalLocalAggregation(dim)

    def forward(self,low,high):
        spatial=self.SpatialGate(high)
        channel=self.ChannelGate(low)
        revised=self.local_aggregate(low,high,channel)
        return self.proj(low*spatial+revised)


class AdaIR(OfficialCarrier):
    def __init__(self,*args,configuration='fre3_local_aggregate_aggregate',**kwargs):
        arm=configuration.removeprefix('fre3_local_aggregate_')
        if arm not in ARMS:raise ValueError(f'Unknown Fre3 local aggregation arm: {arm}')
        super().__init__(*args,configuration='original',**kwargs)
        self.structure_arm=arm
        official_keys=frozenset(self.state_dict())
        if arm!='control':
            old=self.fre3.frequency_refine
            if arm=='conv':new=ConvFreRefine(old.proj.in_channels)
            else:new=AggregateFreRefine(old.proj.in_channels)
            new.load_state_dict(old.state_dict(),strict=False)
            self.fre3.frequency_refine=new
        self.register_buffer(MARKERS[0],torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1],torch.tensor(VERSION))
        self._official_keys=official_keys

    def is_adapter_parameter(self,name):
        return name.startswith((LOCAL_PREFIX,AGG_PREFIX))

    def allowed_missing_from_original(self):
        return MARKERS+(LOCAL_PREFIX,AGG_PREFIX)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if MARKERS[0] in state_dict:
            if int(state_dict[MARKERS[0]])!=ARMS.index(self.structure_arm):
                raise RuntimeError('Cannot load a different Fre3 local aggregation arm')
            if set(state_dict)!=set(self.state_dict()) or int(state_dict[MARKERS[1]])!=VERSION:
                raise RuntimeError('Incomplete/incompatible Fre3 local aggregation checkpoint')
        elif strict or set(state_dict)!=self._official_keys:
            raise RuntimeError('Initialization requires the complete official AdaIR state with strict=False')
        return super().load_state_dict(state_dict,strict=strict,assign=assign)

    def forward(self,image,noise_emb=None,return_relations=False):
        output=super().forward(image,noise_emb)
        return (output,None) if return_relations else output

    def adapter_diagnostics(self):
        if self.structure_arm!='aggregate':return {}
        module=self.fre3.frequency_refine.local_aggregate
        return {'aggregate_gamma':module.gamma.detach(),
                'gate_delta_weight_norm':module.gate_delta.weight.detach().norm()}
