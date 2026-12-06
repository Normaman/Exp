"""AFEM carrier preserved; only its kernel-neighbour allocation is conditioned."""
import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest
from .operators import ARMS,AUDITS,DemandAFEM

PREFIX='local_visual_guidance_'
MARKERS=('_local_visual_guidance_version','_local_visual_guidance_arm')


def is_core(name):
    return name.startswith('bottleneck_enhancer.afem.demand_head.')


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+'supervised',source_state=None,**kwargs):
        kwargs.pop('num_experts',None)
        arm=configuration.removeprefix(PREFIX)
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='bottleneck_afem_rfem_afem',**kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self,source_state,strict=True)
        old=self.bottleneck_enhancer.afem
        replacement=DemandAFEM(old.kernel_generator.in_channels,old.kernel_size,old.row_chunk)
        missing=replacement.load_state_dict(old.state_dict(),strict=False)
        if missing.unexpected_keys or any(not n.startswith('demand_head.') for n in missing.missing_keys):
            raise RuntimeError('Unexpected AFEM transfer mismatch')
        self.bottleneck_enhancer.afem=replacement
        self.arm,self.discarded_keys=arm,()
        self.register_buffer(MARKERS[0],torch.tensor(1))
        self.register_buffer(MARKERS[1],torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            current=self.state_dict()
            if any(k not in current or not torch.equal(v,current[k]) for k,v in source_state.items()):
                raise RuntimeError('Changed an existing source tensor')

    def load_state_dict(self,state_dict,strict=True,assign=False):
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        if MARKERS[0] in self._buffers and (int(state.get(prefix+MARKERS[0],-1))!=1 or
                int(state.get(prefix+MARKERS[1],-1))!=ARMS.index(self.arm)):
            raise RuntimeError('Wrong local-visual-guidance version/arm')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def set_intervention(self,mode):
        if mode not in AUDITS:raise ValueError(mode)
        self.bottleneck_enhancer.afem.demand_audit=mode

    def adapter_diagnostics(self):
        return {**super().adapter_diagnostics(),
            **{k:float(v) for k,v in self.bottleneck_enhancer.afem.latest_demand_stats.items()}}


def optimizer_groups(net,backbone_lr,retained_lr,new_lr):
    groups=dict(backbone=[],retained=[],visual_head=[])
    rates=dict(backbone=backbone_lr,retained=retained_lr,visual_head=new_lr)
    for name,p in net.named_parameters():
        p.requires_grad_(not net.is_permanently_frozen_parameter(name))
        if not p.requires_grad:continue
        retained=net.is_adapter_parameter(name) or name.startswith(('fre1.','fre2.','fre3.','bottleneck_enhancer.'))
        groups['visual_head' if is_core(name) else 'retained' if retained else 'backbone'].append(p)
    result=[dict(name=k,params=v,lr=rates[k]) for k,v in groups.items() if v]
    ids=[id(p) for g in result for p in g['params']]
    if len(set(ids))!=len(ids) or set(ids)!={id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError('Optimizer parameter coverage mismatch')
    return result


def initialization_record(net):
    return dict(arm=net.arm,version=1,
        retained_sha256=tensor_digest({k:v for k,v in net.state_dict().items() if not is_core(k) and k not in MARKERS}),
        all_source_tensors_retained=True,source_equivalent_initialization=True,
        original_fre_unchanged=True,AFEM_kernel_sum_preserved=True,teacher_fit_updates=0,CLIP=False,
        auxiliary_gradient_scope='new demand head ONLY; input descriptor detached AFTER old norm',
        total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        predicted_quantity='bounded local correction magnitude, NOT structure confidence')
