"""Replace all three complete Fre chains; retain exact outside-Fre tensors."""
import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest
from .operators import ARMS, AUDITS, RecoveryFre

PREFIX = 'wavelet_proximal_'
FRE = ('fre1.', 'fre2.', 'fre3.')
MARKERS = ('_wavelet_proximal_version', '_wavelet_proximal_arm')


def is_new(name):
    return name.startswith(FRE) and not name.endswith(('.para1', '.para2'))


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX+'conditional', source_state=None, **kwargs):
        kwargs.pop('num_experts', None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(configuration)
        super().__init__(*args, configuration='bottleneck_afem_rfem_afem', **kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self, source_state, strict=True)
        old_keys = {k for k in self.state_dict() if k.startswith(FRE)}
        self.arm = arm
        for i in (1, 2, 3):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+87931+i)
                setattr(self, f'fre{i}', RecoveryFre(getattr(self, f'fre{i}'), arm))
        self.register_buffer(MARKERS[0], torch.tensor(1))
        self.register_buffer(MARKERS[1], torch.tensor(ARMS.index(arm)))
        retained = {f'fre{i}.{name}' for i in (1,2,3) for name in ('para1', 'para2')}
        self.discarded_keys = tuple(sorted(old_keys-retained))
        if source_state is not None:
            after = {k:v for k,v in self.state_dict().items() if not k.startswith(FRE) and k not in MARKERS}
            expected = {k:v for k,v in source_state.items() if not k.startswith(FRE)}
            if after.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k,v in after.items()):
                raise RuntimeError('Outside-Fre source tensors changed')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if MARKERS[0] in self._buffers and (
                int(state.get(prefix+MARKERS[0], -1)) != 1 or
                int(state.get(prefix+MARKERS[1], -1)) != ARMS.index(self.arm)):
            raise RuntimeError('Wrong wavelet-proximal native arm/version')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def set_intervention(self, mode, levels=(1,2,3)):
        if mode not in AUDITS or not levels or len(set(levels)) != len(levels) or not set(levels)<={1,2,3}:
            raise ValueError((mode, levels))
        for i in (1,2,3):
            getattr(self, f'fre{i}').core.audit_mode = mode if i in levels else 'native'

    def adapter_diagnostics(self):
        out = {}
        for i in (1,2,3):
            fre = getattr(self, f'fre{i}')
            out.update({f'fre{i}_{k}':v for k,v in fre.core.latest_stats.items()})
            out[f'fre{i}_payload_scale_absmean'] = fre.para1.detach().abs().mean()
            out[f'fre{i}_skip_scale_absmean'] = fre.para2.detach().abs().mean()
        return out


def optimizer_groups(net, backbone_lr, retained_lr, new_lr, fitting=False):
    groups = dict(backbone=[], retained_adapters=[], new_recovery=[])
    for level in (1, 2, 3):
        getattr(net, f'fre{level}').core.fitting = fitting
    for name, p in net.named_parameters():
        new = is_new(name)
        active = not net.is_permanently_frozen_parameter(name)
        p.requires_grad_(active and (new or not fitting))
        if not p.requires_grad:
            continue
        retained = name.startswith(FRE) or net.is_adapter_parameter(name)
        groups['new_recovery' if new else 'retained_adapters' if retained else 'backbone'].append(p)
    rates = dict(backbone=backbone_lr, retained_adapters=retained_lr, new_recovery=new_lr)
    result = [dict(name=k, params=v, lr=rates[k]) for k,v in groups.items() if v]
    ids = [id(p) for g in result for p in g['params']]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError('Optimizer coverage mismatch')
    return result


def initialization_record(net):
    return dict(arm=net.arm, total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        new_recovery_parameters=sum(p.numel() for n,p in net.named_parameters() if is_new(n)),
        outside_fre_sha256=tensor_digest({k:v for k,v in net.state_dict().items() if not k.startswith(FRE) and k not in MARKERS}),
        replaced_fre=[1,2,3], old_fft=False, old_guide_ca=False, old_fre_refine=False, old_tail_ca=False,
        reused_linear_initialization='old FreRefine.proj tensors only; new computation',
        source_output_equivalent=False, matched_parameter_shapes=True, matched_flops=True,
        tied_analysis_synthesis=True, iterations=2, threshold_free_fitting=True,
        note='Control threshold parameters have zero functional gradients; effective capacities differ',
        full_channel_subbands=True, loss='final RGB L1 only', task_labels_at_inference=False,
        frozen=[n for n,p in net.named_parameters() if not p.requires_grad])

