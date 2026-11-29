import torch
from net.model_frequency_expert_ablation import AdaIR as OfficialCarrier
from net.model_original import FreRefine
from .operators import LocalCorrection

ARMS=('control','conv','match','supervised')
MARKERS=('_structure_matching_arm','_structure_matching_version')
PREFIX='fre3.frequency_refine.local.'


class PreservedFreRefine(FreRefine):
    def __init__(self,dim,mode):
        super().__init__(dim)
        self.local=LocalCorrection(dim,mode)

    def forward(self,low,high):
        spatial_weight=self.SpatialGate(high)
        channel_weight=self.ChannelGate(low)
        # Original gates and projection stay at their exact pretrained keys.
        revised=self.local(low,high,high*channel_weight)
        return self.proj(low*spatial_weight+revised)


class AdaIR(OfficialCarrier):
    def __init__(self,*args,configuration='structure_matching_supervised',**kwargs):
        arm=configuration.removeprefix('structure_matching_')
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='original',**kwargs)
        self.structure_arm=arm
        self._official_keys=frozenset(self.state_dict())
        if arm!='control':
            old=self.fre3.frequency_refine
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed()+6257)
                new=PreservedFreRefine(old.proj.in_channels,'conv' if arm=='conv' else 'match')
            new.load_state_dict(old.state_dict(),strict=False)
            self.fre3.frequency_refine=new
        for name,value in zip(MARKERS,(ARMS.index(arm),1)):
            self.register_buffer(name,torch.tensor(value))

    def is_adapter_parameter(self,name):return name.startswith(PREFIX)

    def allowed_missing_from_original(self):return MARKERS+(PREFIX,)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if MARKERS[0] in state_dict:
            if int(state_dict[MARKERS[0]])!=ARMS.index(self.structure_arm):
                raise RuntimeError('Cannot load a different structure-matching arm')
            if set(state_dict)!=set(self.state_dict()) or int(state_dict[MARKERS[1]])!=1:
                raise RuntimeError('Incomplete/incompatible structure-matching checkpoint')
        elif strict or set(state_dict)!=self._official_keys:
            raise RuntimeError('Initialization requires complete official weights with strict=False')
        return super().load_state_dict(state_dict,strict=strict,assign=assign)

    def forward(self,image,noise_emb=None,return_relations=False):
        if self.structure_arm=='control':
            restored=super().forward(image,noise_emb)
            return (restored,None) if return_relations else restored
        local=self.fre3.frequency_refine.local
        local.capture=return_relations
        local.log_prob=None
        try:
            restored=super().forward(image,noise_emb)
            return (restored,local.log_prob) if return_relations else restored
        finally:
            local.capture=False
            local.log_prob=None

    def adapter_diagnostics(self):
        if self.structure_arm=='control':return {}
        return {'local_gamma':self.fre3.frequency_refine.local.gamma.detach()}
