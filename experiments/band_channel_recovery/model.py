"""Three COMPLETE Fre replacements; exact pretrained carrier outside Fre."""
import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest, optimizer_groups
from .operators import ARMS, AUDITS, RecoveryFre

PREFIX = 'band_channel_recovery_'
FRE_PREFIXES = ('fre1.','fre2.','fre3.')
MARKERS = ('_band_channel_recovery_version','_band_channel_recovery_arm')


def is_core(name):
    return name.startswith(FRE_PREFIXES) and not name.endswith(('.para1','.para2'))


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+'joint',source_state=None,**kwargs):
        kwargs.pop('num_experts',None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args,configuration='bottleneck_afem_rfem_afem',**kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self,source_state,strict=True)
        self.arm = arm
        self.discarded_keys = tuple(n for n in self.state_dict() if n.startswith(FRE_PREFIXES) and not n.endswith(('.para1','.para2')))
        for level in (1,2,3):
            setattr(self,f'fre{level}',RecoveryFre(getattr(self,f'fre{level}'),arm))
        self.register_buffer(MARKERS[0],torch.tensor(1))
        self.register_buffer(MARKERS[1],torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            kept = {k:v for k,v in self.state_dict().items() if not k.startswith(FRE_PREFIXES) and k not in MARKERS}
            expected = {k:v for k,v in source_state.items() if not k.startswith(FRE_PREFIXES)}
            if kept.keys()!=expected.keys() or any(not torch.equal(v,expected[k]) for k,v in kept.items()):
                raise RuntimeError('Changed pretrained non-Fre tensors')

    def load_state_dict(self,state_dict,strict=True,assign=False):
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        if MARKERS[0] in self._buffers and (int(state.get(prefix+MARKERS[0],-1))!=1 or
                int(state.get(prefix+MARKERS[1],-1))!=ARMS.index(self.arm)):
            raise RuntimeError('Wrong band-channel arm/version')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def set_intervention(self,mode,levels=(1,2,3)):
        if mode not in AUDITS or not set(levels)<={1,2,3}:
            raise ValueError((mode,levels))
        for level in (1,2,3):
            getattr(self,f'fre{level}').core.audit = mode if level in levels else 'native'

    def adapter_diagnostics(self):
        stats={f'fre{i}_{k}':v for i in (1,2,3) for k,v in getattr(self,f'fre{i}').core.latest_stats.items()}
        for i in (1,2,3):
            fre=getattr(self,f'fre{i}')
            stats[f'fre{i}_payload_scale_absmean']=fre.para1.detach().abs().mean()
            stats[f'fre{i}_skip_scale_absmean']=fre.para2.detach().abs().mean()
        return stats


def initialization_record(net):
    return dict(arm=net.arm,version=1,
        non_fre_sha256=tensor_digest({k:v for k,v in net.state_dict().items() if not k.startswith(FRE_PREFIXES) and k not in MARKERS}),
        total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        original_fft=False,old_guide_ca=False,old_frequency_refine=False,old_tail_ca=False,
        base_fusion_bypass=False,zero_readout=False,value_channel_compression=False,
        attention_axis='per-region joint subband/channel; NOT spatial token attention',
        all_active_backbone_unfrozen=True,original_output_equivalent=False,
        initialization='per-arm bounded full-Fre I/O fit; equal budget, NOT identical initial outputs')
