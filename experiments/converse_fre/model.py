"""Replace FreRefine at all scales; preserve the trained observation/writeback interfaces."""
import torch
from torch import nn

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest
from .operators import ARMS, AUDITS, JointInverseRecovery

PREFIX = 'converse_fre_'
MARKERS = ('_converse_fre_version', '_converse_fre_arm')
CORE_PREFIXES = tuple(f'fre{i}.frequency_refine.' for i in (1, 2, 3))


def is_core(name):
    return name.startswith(CORE_PREFIXES)


def is_solver(name):
    return is_core(name) and name.endswith(('.kernel_low', '.kernel_high', '.log_regularization'))


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX + 'inverse', source_state=None, **kwargs):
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
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 43971 + i)
                fre.frequency_refine = JointInverseRecovery(fre.frequency_refine, arm)
        self.register_buffer(MARKERS[0], torch.tensor(1))
        self.register_buffer(MARKERS[1], torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            kept = {k: v for k, v in self.state_dict().items() if not is_core(k) and k not in MARKERS}
            expected = {k: v for k, v in source_state.items() if not is_core(k)}
            if kept.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k, v in kept.items()):
                raise RuntimeError('Changed pretrained tensors outside FreRefine')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if MARKERS[0] in self._buffers and (int(state.get(prefix + MARKERS[0], -1)) != 1 or
                int(state.get(prefix + MARKERS[1], -1)) != ARMS.index(self.arm)):
            raise RuntimeError('Wrong Converse-Fre native arm/version')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def load_common_preparation(self, state):
        if int(state.get(MARKERS[1], -1)) != ARMS.index('direct'):
            raise RuntimeError('Common preparation must be the direct arm')
        current = self.state_dict()
        for name, value in state.items():
            # Prepared files are loaded on CPU; audit callers can already have
            # moved the model to CUDA. Compare VALUES on one device, then let
            # load_state_dict perform the normal CPU -> model-device copies.
            if is_solver(name) and not torch.equal(value.detach().cpu(), current[name].detach().cpu()):
                raise RuntimeError('Common preparation must retain identity kernels and initial lambda')
        state = dict(state)
        state[MARKERS[1]] = self._buffers[MARKERS[1]].clone()
        return self.load_state_dict(state, strict=True)

    def set_intervention(self, mode, levels=(1, 2, 3)):
        if mode not in AUDITS or not levels or len(set(levels)) != len(levels) or not set(levels) <= {1, 2, 3}:
            raise ValueError((mode, levels))
        for i in (1, 2, 3):
            getattr(self, f'fre{i}').frequency_refine.audit_mode = mode if i in levels else 'native'

    def adapter_diagnostics(self):
        out = {}
        for i in (1, 2, 3):
            fre = getattr(self, f'fre{i}')
            out.update({f'fre{i}_{k}': v for k, v in fre.frequency_refine.latest_stats.items()})
            out[f'fre{i}_payload_scale_absmean'] = fre.para1.detach().abs().mean()
            out[f'fre{i}_skip_scale_absmean'] = fre.para2.detach().abs().mean()
        return out


def optimizer_groups(net, backbone_lr, retained_lr, new_lr, *, fitting=False, carrier_adapter_lr=5e-5):
    groups = dict(backbone=[], retained_frequency=[], carrier_adapters=[], new_inverse_core=[])
    for name, p in net.named_parameters():
        active = not net.is_permanently_frozen_parameter(name)
        p.requires_grad_(active and (not fitting or (is_core(name) and not is_solver(name))))
        if not p.requires_grad:
            continue
        key = ('new_inverse_core' if is_core(name) else 'carrier_adapters' if net.is_adapter_parameter(name)
               else 'retained_frequency' if name.startswith(('fre1.', 'fre2.', 'fre3.')) else 'backbone')
        groups[key].append(p)
    rates = dict(backbone=backbone_lr, retained_frequency=retained_lr,
                 carrier_adapters=carrier_adapter_lr, new_inverse_core=new_lr)
    result = [dict(name=k, params=v, lr=rates[k]) for k, v in groups.items() if v]
    ids = [id(p) for g in result for p in g['params']]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError('Optimizer coverage mismatch')
    return result


def initialization_record(net):
    return dict(arm=net.arm, version=1, replaced_fre_refine=[1, 2, 3],
        total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        core_parameters=sum(p.numel() for n, p in net.named_parameters() if is_core(n)),
        retained_sha256=tensor_digest({k: v for k, v in net.state_dict().items() if not is_core(k) and k not in MARKERS}),
        old_rgb_fft=True, old_front_guide_ca=True, old_tail_ca=True, old_fre_refine=False,
        old_spatial_gate=False, old_channel_gate=False, source_output_equivalent=False,
        paired_initial_function='same delta kernels/lambda/shared fitted float tensors; FP32 tolerance checked',
        matched_parameter_shapes=True, matched_flops=False, circular_boundaries=True,
        fixed_spatial_kernel_support=5, spatially_varying_kernel=False,
        note='Two-observation feature inverse fusion; not a physical five-task degradation model',
        frozen=[n for n, p in net.named_parameters() if not p.requires_grad])
