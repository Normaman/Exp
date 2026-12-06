"""Only fre1/2/3 change. Keep encoder, decoder, skips, Star, TKSA and RFEM/AFEM."""
import torch
from torch import nn
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest,optimizer_groups
from .operators import ARMS,AUDITS,RecoveryFre

PREFIX='afem_fre_replace_'
FRE_PREFIXES=('fre1.','fre2.','fre3.')
MARKERS=('_afem_fre_replace_version','_afem_fre_replace_arm')


def is_core(name):
    return name.startswith(FRE_PREFIXES) and not name.endswith(('.para1','.para2'))


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+'spectral',source_state=None,**kwargs):
        kwargs.pop('num_experts',None)
        arm=configuration.removeprefix(PREFIX)
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='bottleneck_afem_rfem_afem',**kwargs)
        if source_state is not None:nn.Module.load_state_dict(self,source_state,strict=True)
        self.arm=arm
        self.discarded_keys=tuple(k for k in self.state_dict() if is_core(k))
        for i in (1,2,3):setattr(self,f'fre{i}',RecoveryFre(getattr(self,f'fre{i}'),arm))
        self.register_buffer(MARKERS[0],torch.tensor(1))
        self.register_buffer(MARKERS[1],torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            kept={k:v for k,v in self.state_dict().items() if not k.startswith(FRE_PREFIXES) and k not in MARKERS}
            expected={k:v for k,v in source_state.items() if not k.startswith(FRE_PREFIXES)}
            if kept.keys()!=expected.keys() or any(not torch.equal(v,expected[k]) for k,v in kept.items()):
                raise RuntimeError('Changed non-Fre source tensors')

    def load_state_dict(self,state_dict,strict=True,assign=False):
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        if MARKERS[0] in self._buffers and (int(state.get(prefix+MARKERS[0],-1))!=1 or
                int(state.get(prefix+MARKERS[1],-1))!=ARMS.index(self.arm)):
            raise RuntimeError('Wrong native AFEM-Fre version/arm')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def load_common_preparation(self,state):
        if int(state.get(MARKERS[1],-1))!=ARMS.index('dynamic'):
            raise RuntimeError('Common initialization must use dynamic arm')
        if any(torch.count_nonzero(v) for k,v in state.items() if is_core(k) and '.gain_generator.' in k):
            raise RuntimeError('Common gain generators must be exactly zero')
        state=dict(state);state[MARKERS[1]]=self._buffers[MARKERS[1]].clone()
        return self.load_state_dict(state,strict=True)

    def set_neutral_gains(self,enabled):
        for i in (1,2,3):getattr(self,f'fre{i}').core.neutral_gains=enabled

    def set_intervention(self,mode,levels=(1,2,3)):
        if mode not in AUDITS or not set(levels)<={1,2,3}:raise ValueError((mode,levels))
        for i in (1,2,3):getattr(self,f'fre{i}').core.audit_mode=mode if i in levels else 'native'

    def adapter_diagnostics(self):
        result={}
        for i in (1,2,3):
            fre=getattr(self,f'fre{i}')
            result.update({f'fre{i}_{k}':v for k,v in fre.core.latest_stats.items()})
            result[f'fre{i}_payload_scale_absmean']=fre.para1.detach().abs().mean()
            result[f'fre{i}_skip_scale_absmean']=fre.para2.detach().abs().mean()
        return result


def initialization_record(net):
    return dict(arm=net.arm,version=1,
        non_fre_sha256=tensor_digest({k:v for k,v in net.state_dict().items() if not k.startswith(FRE_PREFIXES) and k not in MARKERS}),
        total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        original_fft=False,old_guide_ca=False,old_frequency_refine=False,old_tail_ca=False,
        decoder_replacement=False,original_output_equivalent=False,
        kernel_channels='shared across feature channels; dense pointwise value/readout',
        initialization='shared neutral-gain bounded full-Fre fitting; equal paired initial outputs')
