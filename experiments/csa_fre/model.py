"""AFEM carrier with ALL THREE FreRefine bodies replaced, not whole Fre bodies."""
import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest
from .operators import ARMS, AUDITS, SpatialCrossBandRefine

PREFIX = 'csa_fre_'
MARKERS = ('_csa_fre_version', '_csa_fre_arm')


def is_core(name):
    return name.startswith(tuple(f'fre{i}.frequency_refine.' for i in (1, 2, 3)))


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX+'decomposed', source_state=None, **kwargs):
        kwargs.pop('num_experts', None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration='bottleneck_afem_rfem_afem', **kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self, source_state, strict=True)
        self.arm = arm
        self.discarded_keys = tuple(n for n in self.state_dict() if is_core(n))
        for i in (1, 2, 3):
            fre = getattr(self, f'fre{i}')
            fre.frequency_refine = SpatialCrossBandRefine(fre.para1.numel(), arm, old=fre.frequency_refine)
        self.register_buffer(MARKERS[0], torch.tensor(1))
        self.register_buffer(MARKERS[1], torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            remaining = {k:v for k,v in self.state_dict().items() if not is_core(k) and k not in MARKERS}
            expected = {k:v for k,v in source_state.items() if not is_core(k)}
            if remaining.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k,v in remaining.items()):
                raise RuntimeError('Changed retained pretrained tensors')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if MARKERS[0] in self._buffers and (
                int(state.get(prefix+MARKERS[0], -1)) != 1 or
                int(state.get(prefix+MARKERS[1], -1)) != ARMS.index(self.arm)):
            raise RuntimeError('Wrong native CSA-Fre arm/version')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def load_common_preparation(self, state):
        if int(state.get(MARKERS[0], -1)) != 1 or int(state.get(MARKERS[1], -1)) != 0:
            raise RuntimeError('Common preparation must be the window arm')
        if any(state[f'fre{i}.frequency_refine.exchange_readout.weight'].count_nonzero() for i in (1,2,3)):
            raise RuntimeError('Common preparation must not train attention readouts')
        state = dict(state)
        state[MARKERS[1]] = self._buffers[MARKERS[1]].detach().clone()
        self.load_state_dict(state, strict=True)

    def set_intervention(self, mode, levels=(1,2,3)):
        if mode not in AUDITS or not set(levels) <= {1,2,3}:
            raise ValueError((mode, levels))
        for i in (1,2,3):
            getattr(self, f'fre{i}').frequency_refine.audit = mode if i in levels else 'native'

    def adapter_diagnostics(self):
        return {f'fre{i}_{k}':v for i in (1,2,3)
                for k,v in getattr(self,f'fre{i}').frequency_refine.latest_stats.items()}


def optimizer_groups(net, backbone_lr, retained_lr, new_lr):
    groups = dict(backbone=[], retained=[], interaction=[])
    for name, p in net.named_parameters():
        p.requires_grad_(not net.is_permanently_frozen_parameter(name))
        if p.requires_grad:
            retained = name.startswith(('fre1.', 'fre2.', 'fre3.', 'bottleneck_enhancer.')) or net.is_adapter_parameter(name)
            groups['interaction' if is_core(name) else 'retained' if retained else 'backbone'].append(p)
    rates = dict(backbone=backbone_lr, retained=retained_lr, interaction=new_lr)
    result = [dict(name=k, params=v, lr=rates[k]) for k,v in groups.items() if v]
    ids = [id(p) for group in result for p in group['params']]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError('Optimizer coverage mismatch')
    return result


def initialization_record(net):
    state = net.state_dict()
    return dict(arm=net.arm, retained_sha256=tensor_digest({k:v for k,v in state.items()
        if not is_core(k) and k not in MARKERS}),
        total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        frozen_legacy_names=[n for n,p in net.named_parameters() if not p.requires_grad],
        all_active_backbone_unfrozen=True, replaced='fre1/fre2/fre3.frequency_refine',
        retained='soft FFT/front guide CA/tail CA/para1/para2/AFEM/Star/TKSA',
        initial_output='common calibrated linear fusion; zero attention write; NOT original-output equivalence',
        spatial_window=4, heads=4, alpha_mixing=False, loss='final RGB L1 only')
