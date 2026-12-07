"""Keep trained FFT/front CA/tail CA; replace FreRefine at all three scales."""
import torch
from torch import nn
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest
from .operators import ARMS, AUDITS, OverlapRecovery

PREFIX = 'overlap_guided_fre_'
MARKERS = ('_overlap_guided_fre_version', '_overlap_guided_fre_arm')
CORE_PREFIXES = tuple(f'fre{i}.frequency_refine.' for i in (1, 2, 3))


def is_core(name):
    return name.startswith(CORE_PREFIXES)


def is_guide(name):
    return name.startswith(('fre1.', 'fre2.', 'fre3.')) and any(
        '.' + part + '.' in name for part in ('conv1', 'band_cutoff', 'channel_cross_l', 'channel_cross_h'))


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX + 'guided', source_state=None, **kwargs):
        kwargs.pop('num_experts', None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(configuration)
        super().__init__(*args, configuration='bottleneck_afem_rfem_afem', **kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self, source_state, strict=True)
        self.arm = arm
        self.discarded_keys = tuple(k for k in self.state_dict() if is_core(k) and '.proj.' not in k)
        for i in (1, 2, 3):
            fre = getattr(self, f'fre{i}')
            fre.frequency_refine = OverlapRecovery(fre.frequency_refine, fre.channel_cross_agg.num_head, arm)
        self.register_buffer(MARKERS[0], torch.tensor(1))
        self.register_buffer(MARKERS[1], torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            kept = {k: v for k, v in self.state_dict().items() if not is_core(k) and k not in MARKERS}
            expected = {k: v for k, v in source_state.items() if not is_core(k)}
            if kept.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k, v in kept.items()):
                raise RuntimeError('Changed retained source tensors outside FreRefine')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if MARKERS[0] in self._buffers and (int(state.get(prefix + MARKERS[0], -1)) != 1 or
                int(state.get(prefix + MARKERS[1], -1)) != ARMS.index(self.arm)):
            raise RuntimeError('Wrong overlap-guided native arm/version')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def load_common_preparation(self, state):
        if int(state.get(MARKERS[1], -1)) != ARMS.index('spatial'):
            raise RuntimeError('Common preparation must use the spatial arm')
        for name, value in state.items():
            if is_core(name) and '.guide_delta.' in name and torch.count_nonzero(value):
                raise RuntimeError('Common condition projections must be zero for exact paired initialization')
        state = dict(state)
        state[MARKERS[1]] = self._buffers[MARKERS[1]].clone()
        return self.load_state_dict(state, strict=True)

    def set_intervention(self, mode, levels=(1, 2, 3)):
        if mode not in AUDITS or not levels or not set(levels) <= {1, 2, 3}:
            raise ValueError((mode, levels))
        for i in (1, 2, 3):
            getattr(self, f'fre{i}').frequency_refine.audit_mode = mode if i in levels else 'native'

    def adapter_diagnostics(self):
        result = {}
        for i in (1, 2, 3):
            fre = getattr(self, f'fre{i}')
            result.update({f'fre{i}_{k}': v for k, v in fre.frequency_refine.latest_stats.items()})
            result[f'fre{i}_payload_scale_absmean'] = fre.para1.detach().abs().mean()
            result[f'fre{i}_skip_scale_absmean'] = fre.para2.detach().abs().mean()
        return result


def optimizer_groups(net, backbone_lr, retained_lr, new_lr):
    groups = dict(backbone=[], retained_adapters=[], new_spatial_core=[])
    for name, p in net.named_parameters():
        inactive = net.is_permanently_frozen_parameter(name) or (net.arm == 'spatial' and is_guide(name))
        p.requires_grad_(not inactive)
        if inactive:
            continue
        retained = name.startswith(('fre1.', 'fre2.', 'fre3.')) or net.is_adapter_parameter(name)
        key = 'new_spatial_core' if is_core(name) else 'retained_adapters' if retained else 'backbone'
        groups[key].append(p)
    rates = dict(backbone=backbone_lr, retained_adapters=retained_lr, new_spatial_core=new_lr)
    result = [dict(name=k, params=v, lr=rates[k]) for k, v in groups.items() if v]
    ids = [id(p) for g in result for p in g['params']]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError('Optimizer coverage mismatch')
    return result


def initialization_record(net):
    return dict(arm=net.arm, version=1,
        retained_sha256=tensor_digest({k: v for k, v in net.state_dict().items() if not is_core(k) and k not in MARKERS}),
        total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        original_rgb_fft=True, old_guide_ca=True, old_tail_ca=True, old_FreRefine=False,
        replacement='ALL three FreRefine cores; query8, overlapping K/V12; attention before nonzero FFN',
        copied_core_projection='frequency_refine.proj -> frequency_refine.project_out',
        guided_kv=net.arm == 'guided', original_output_equivalent=False, paired_initial_function_identical=True,
        equal_stored_parameter_count=True, equal_effective_capacity=False,
        frozen=[n for n, p in net.named_parameters() if not p.requires_grad],
        note='Spatial control freezes unused FFT/front guide tensors; guided unfreezes all active tensors. '
             'No claim that content matching equals clean structure identification.')
