import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from experiments.cross_scale_encoder.model import AdaIR as CrossCarrier, MARKERS as CROSS_MARKERS, ARMS as CROSS_ARMS
from .operators import ReplacementAttention
from .prototypes import load_bank

ARMS=('guided','calibrated','lg','control')
TARGET='decoder_level1.2.attn'
MARKERS=('_qurec_main_arm','_qurec_main_version')


class AdaIR(CrossCarrier):
    def __init__(self,*args,configuration='qurec_main_guided',prototype_bank=None,**kwargs):
        arm=configuration.removeprefix('qurec_main_')
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='cross_scale_encoder_cross',**kwargs)
        self._carrier_keys=frozenset(self.state_dict());self.structure_arm=arm
        if arm!='control':
            legacy=self.get_submodule(TARGET)
            bank=(load_bank() if prototype_bank is None else prototype_bank) if arm=='guided' else None
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+20261103)
                self.decoder_level1[2].attn=ReplacementAttention(legacy,arm,bank)
        for name,value in zip(MARKERS,(ARMS.index(arm),1)):self.register_buffer(name,torch.tensor(value))

    def is_adapter_parameter(self,name):return name.startswith(TARGET+'.replacement.')

    def is_permanently_frozen_parameter(self,name):return self.structure_arm!='control' and name.startswith(TARGET+'.legacy.')

    def allowed_missing_from_original(self):return MARKERS+(TARGET+'.replacement.',TARGET+'.replacement_progress')

    def _stage(self,module,value):
        # The replaced block exposes differentiable routing probabilities for its weak loss.
        # Keep it eager in ALL arms; checkpoint the other original TransformerBlocks.
        target_block=self.decoder_level1[2]
        for block in module:
            value=(checkpoint(block,value,use_reentrant=False)
                   if block is not target_block and self.training and torch.is_grad_enabled() else block(value))
        return value

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if MARKERS[0] in state_dict:
            if (int(state_dict[MARKERS[0]])!=ARMS.index(self.structure_arm)
                    or int(state_dict.get(MARKERS[1],0))!=1 or set(state_dict)!=set(self.state_dict())):
                raise RuntimeError('Wrong or incomplete QuReC-main checkpoint')
            state=dict(state_dict)
        else:
            if strict or set(state_dict)!=self._carrier_keys:
                raise RuntimeError('Initialization needs the complete trained cross carrier with strict=False')
            state=dict(state_dict)
            if self.structure_arm!='control':
                prefix=TARGET+'.';legacy={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
                for key in list(state):
                    if key.startswith(prefix):state.pop(key)
                state.update({prefix+'legacy.'+k:v for k,v in legacy.items()})
                c=legacy['qkv.weight'].shape[1];new=prefix+'replacement.'
                state[new+'q.weight']=legacy['qkv.weight'][:c,:,0,0].clone()
                state[new+'kv.weight']=legacy['qkv.weight'][c:,:,0,0].clone()
                # MDTA and spatial AV have different response scales. Copying the
                # pretrained output map amplified this response by ~60x on a real
                # rain holdout patch. Start the replacement residual at zero;
                # a finite bridge supplies the old response while the new map learns.
                state[new+'proj.weight']=torch.zeros_like(legacy['project_out.weight'][:,:,0,0])
                bias=legacy.get('qkv.bias',legacy['qkv.weight'].new_zeros(3*c))
                state[new+'q.bias']=bias[:c].clone();state[new+'kv.bias']=bias[c:].clone()
                state[new+'proj.bias']=legacy['qkv.weight'].new_zeros(c)
        if int(state.get(CROSS_MARKERS[0],-1))!=CROSS_ARMS.index('cross') or int(state.get(CROSS_MARKERS[1],0))!=1:
            raise RuntimeError('Initialization must preserve the cross carrier identity')
        result=nn.Module.load_state_dict(self,state,strict=strict,assign=assign)
        if self.structure_arm!='control':
            layer=self.get_submodule(TARGET)
            layer.set_progress(float(state.get(TARGET+'.replacement_progress',0.)))
        return result

    def set_replacement_progress(self,progress):
        if self.structure_arm!='control':self.get_submodule(TARGET).set_progress(progress)

    @property
    def replacement_complete(self):return self.structure_arm=='control' or self.get_submodule(TARGET)._progress==1.

    def forward(self,image,noise_emb=None,return_relations=False,return_aux=False):
        layer=None if self.structure_arm=='control' else self.get_submodule(TARGET)
        if layer is not None:layer.capture,layer.cache,layer.probabilities=return_aux,None,None
        try:
            restored=super().forward(image,noise_emb)
            if return_aux:
                stats={} if layer is None else dict(layer.cache or {})
                if layer is not None and layer.probabilities is not None:stats['route_probabilities']=layer.probabilities
                return restored,stats
            return (restored,None) if return_relations else restored
        finally:
            if layer is not None:layer.capture,layer.cache,layer.probabilities=False,None,None

    def adapter_diagnostics(self):
        stats=super().adapter_diagnostics()
        stats['local_replacement_progress']=self.output.weight.new_tensor(1. if self.structure_arm=='control' else self.get_submodule(TARGET)._progress)
        return stats
