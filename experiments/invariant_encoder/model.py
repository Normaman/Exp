import math
import torch
from torch import nn
from experiments.spatial_frequency.model import AdaIR as DualCarrier
from .operators import EncoderStructureAttention

ARMS=('control','paired','match','aligned')
MARKERS=('_invariant_encoder_arm','_invariant_encoder_version','_encoder_progress')


class AdaIR(DualCarrier):
    def __init__(self,*args,configuration='invariant_encoder_aligned',**kwargs):
        arm=configuration.removeprefix('invariant_encoder_')
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='spatial_frequency_dual',**kwargs)
        DualCarrier.set_fusion_progress(self,1.)
        self._carrier_keys=frozenset(self.state_dict());self.encoder_arm=arm
        self.targets=tuple(f'{stage}.{len(getattr(self,stage))-1}.attn' for stage in ('encoder_level1','encoder_level2'))
        if arm in ('match','aligned'):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+76231)
                for name in self.targets:
                    previous=self.get_submodule(name)
                    attention=EncoderStructureAttention(previous.qkv.in_channels,previous.num_heads,previous.qkv.bias is not None)
                    attention.load_state_dict(previous.state_dict(),strict=False)
                    attention.initialize_structure_from_source()
                    stage,index,_=name.split('.');getattr(self,stage)[int(index)].attn=attention
        for key,value in zip(MARKERS,(ARMS.index(arm),1,1. if arm in ('control','paired') else 0.)):
            self.register_buffer(key,torch.tensor(value))
        self.set_fusion_progress(float(self._encoder_progress))

    def set_fusion_progress(self,value):
        if not hasattr(self,'encoder_arm'):return DualCarrier.set_fusion_progress(self,value)
        if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid encoder migration')
        DualCarrier.set_fusion_progress(self,1.)
        value=float(torch.tensor(1. if self.encoder_arm in ('control','paired') else value));self._encoder_progress.fill_(value)
        if self.encoder_arm in ('match','aligned'):
            for name in self.targets:self.get_submodule(name).progress=value

    @property
    def fully_fused(self):return self.encoder_arm in ('control','paired') or float(self._encoder_progress)==1.

    def is_adapter_parameter(self,name):
        return DualCarrier.is_adapter_parameter(self,name) or any(name.startswith(t+'.structure') for t in self.targets)

    def allowed_missing_from_original(self):return MARKERS+tuple(t+'.structure' for t in self.targets)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        state=dict(state_dict);native=MARKERS[0] in state
        if native:
            if set(state)!=set(self.state_dict()) or int(state[MARKERS[0]])!=ARMS.index(self.encoder_arm):raise RuntimeError('Wrong/incomplete encoder checkpoint')
        elif strict or set(state)!=self._carrier_keys:raise RuntimeError('Complete trained dual carrier required')
        result=nn.Module.load_state_dict(self,state,strict=strict,assign=assign)
        if not native and self.encoder_arm in ('match','aligned'):
            for name in self.targets:self.get_submodule(name).initialize_structure_from_source()
        return result

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        if (int(state_dict.get(prefix+'_spatial_frequency_arm',-1))!=3
                or float(state_dict.get(prefix+'_fusion_progress',-1))!=1.):raise RuntimeError('Fully trained dual carrier required')
        if prefix+MARKERS[0] in state_dict:
            if int(state_dict[prefix+MARKERS[0]])!=ARMS.index(self.encoder_arm) or int(state_dict.get(prefix+MARKERS[1],0))!=1:raise RuntimeError('Encoder arm/version mismatch')
        nn.Module._load_from_state_dict(self,state_dict,prefix,*args,**kwargs)
        self.set_fusion_progress(float(self._encoder_progress))

    def set_audit_mode(self,mode):
        selected=self.targets
        if ':' in mode:
            stage,mode=mode.split(':',1)
            if stage not in ('enc1','enc2'):raise ValueError('Unknown encoder stage')
            selected=(self.targets[0 if stage=='enc1' else 1],)
        if mode not in ('native','legacy','uniform','shuffle','oracle'):raise ValueError('Unknown encoder audit')
        if self.encoder_arm in ('match','aligned'):
            for name in self.targets:self.get_submodule(name).audit_mode=mode if name in selected else 'native'

    def forward(self,image,noise_emb=None,return_features=False,oracle_clean=None):
        layers=[self.get_submodule(n) for n in self.targets] if self.encoder_arm in ('match','aligned') else []
        for layer in layers:layer.capture=return_features;layer.cached_input=None;layer.oracle_clean=oracle_clean
        try:
            restored=super().forward(image,noise_emb)
            return (restored,{n:self.get_submodule(n).cached_input for n in self.targets}) if return_features and layers else (restored,{}) if return_features else restored
        finally:
            for layer in layers:layer.capture=False;layer.cached_input=None;layer.oracle_clean=None

    def adapter_diagnostics(self):
        result=DualCarrier.adapter_diagnostics(self);result['encoder_migration_progress']=self._encoder_progress.detach()
        return result
