"""Three replacement Fre modules, exact pretrained tensors OUTSIDE Fre."""
import torch
from torch import nn
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest
from .operators import ARMS,AUDITS,RecoveryFre,GROUPS

PREFIX='channel_kernel_fre_'
FRE_PREFIXES=('fre1.','fre2.','fre3.')
MARKERS=('_channel_kernel_fre_version','_channel_kernel_fre_arm')


def is_core(name):return name.startswith(FRE_PREFIXES) and not name.endswith(('.para1','.para2'))


def family(arm):return 'local' if arm=='local' else 'channel'


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+'grouped',source_state=None,**kwargs):
        kwargs.pop('num_experts',None)
        arm=configuration.removeprefix(PREFIX)
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(*args,configuration='bottleneck_afem_rfem_afem',**kwargs)
        if source_state is not None:nn.Module.load_state_dict(self,source_state,strict=True)
        self.arm=arm;old_fre_keys=tuple(k for k in self.state_dict() if is_core(k))
        for i in (1,2,3):setattr(self,f'fre{i}',RecoveryFre(getattr(self,f'fre{i}'),arm))
        self.projection_transfers={}
        for i in (1,2,3):
            root=f'fre{i}.';old=root+'channel_cross_agg.'
            pairs={'value':('kv','V half'),'value_dw':('kv_dwconv','V half'),
                   'readout':('project_out','full')}
            if arm!='local':pairs.update({'mixer.q':('q','full'),'mixer.q_dw':('q_dwconv','full'),
                'mixer.k':('kv','K half'),'mixer.k_dw':('kv_dwconv','K half')})
            current=self.state_dict()
            for target,(origin,part) in pairs.items():
                for suffix in ('weight','bias'):
                    name=root+target+'.'+suffix
                    if name in current:self.projection_transfers[name]=dict(source=old+origin+'.'+suffix,part=part)
            if arm!='local':self.projection_transfers[root+'mixer.temperature']=dict(source=old+'temperature',part='full')
        used={v['source'] for v in self.projection_transfers.values()}
        self.discarded_keys=tuple(k for k in old_fre_keys if k not in used)
        self.register_buffer(MARKERS[0],torch.tensor(1));self.register_buffer(MARKERS[1],torch.tensor(ARMS.index(arm)))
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
            raise RuntimeError('Wrong channel-kernel native arm/version')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def load_common_preparation(self,state):
        base=family(self.arm)
        if int(state.get(MARKERS[1],-1))!=ARMS.index(base):raise RuntimeError('Wrong preparation FAMILY')
        for name,value in state.items():
            if is_core(name) and '.gain_generator.' in name and torch.count_nonzero(value):
                raise RuntimeError('Common gains must be neutral')
            if is_core(name) and any(s in name for s in ('.gain_generator.','.kernel_generator.')):
                groups=value.reshape(GROUPS,-1,*value.shape[1:])
                if not torch.equal(groups,groups[:1].expand_as(groups)):
                    raise RuntimeError('Common preparation must tie channel-group fields')
        state=dict(state);state[MARKERS[1]]=self._buffers[MARKERS[1]].clone()
        return self.load_state_dict(state,strict=True)

    def set_neutral_gains(self,enabled):
        for i in (1,2,3):getattr(self,f'fre{i}').core.neutral_gains=enabled

    def set_shared_kernels(self,enabled):
        for i in (1,2,3):getattr(self,f'fre{i}').core.force_shared=enabled

    @torch.no_grad()
    def tie_kernel_parameters_(self):
        for i in (1,2,3):getattr(self,f'fre{i}').core.tie_parameters_()

    def set_intervention(self,mode,levels=(1,2,3)):
        if mode not in AUDITS or not set(levels)<={1,2,3}:raise ValueError((mode,levels))
        for i in (1,2,3):getattr(self,f'fre{i}').core.audit_mode=mode if i in levels else 'native'

    def adapter_diagnostics(self):
        result={}
        for i in (1,2,3):
            fre=getattr(self,f'fre{i}')
            result.update({f'fre{i}_{k}':v for k,v in fre.core.latest_stats.items()})
            if fre.mixer is not None:result.update({f'fre{i}_{k}':v for k,v in fre.mixer.latest_stats.items()})
            result[f'fre{i}_payload_scale_absmean']=fre.para1.detach().abs().mean()
            result[f'fre{i}_skip_scale_absmean']=fre.para2.detach().abs().mean()
        return result


def optimizer_groups(net,backbone_lr,retained_lr,new_lr):
    groups=dict(backbone=[],retained_adapters=[],new_kernels=[])
    for name,p in net.named_parameters():
        p.requires_grad_(True)
        if name.startswith(FRE_PREFIXES):key='new_kernels' if '.core.' in name else 'retained_adapters'
        else:key='retained_adapters' if net.is_adapter_parameter(name) else 'backbone'
        groups[key].append(p)
    rates=dict(backbone=backbone_lr,retained_adapters=retained_lr,new_kernels=new_lr)
    result=[dict(name=k,params=v,lr=rates[k]) for k,v in groups.items() if v]
    ids=[id(p) for g in result for p in g['params']]
    if len(set(ids))!=len(ids) or set(ids)!={id(p) for p in net.parameters()}:raise RuntimeError('Optimizer coverage mismatch')
    return result


def initialization_record(net):
    return dict(arm=net.arm,version=1,
        non_fre_sha256=tensor_digest({k:v for k,v in net.state_dict().items() if not k.startswith(FRE_PREFIXES) and k not in MARKERS}),
        total_parameters=sum(p.numel() for p in net.parameters()),trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        original_rgb_fft=False,old_FreRefine=False,old_guide_ca=False,old_tail_ca_call=False,
        reused_tail_projection_weights=True,projection_transfers=net.projection_transfers,
        current_feature_QK=net.arm!='local',local_kernel_before_channel_aggregation=True,
        channel_groups=GROUPS,grouped_operation=net.arm.startswith('grouped'),
        all_active_backbone_unfrozen=True,original_output_equivalent=False,
        initialization='local own bounded fit; channel/grouped/grouped_flat common tied-kernel neutral-gain fit',
        local_vs_channel_capacity_matched=False,channel_vs_grouped_capacity_matched=True)
