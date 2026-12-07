"""Source-compatible all-three-scale sampling generalization of FreRefine."""
import torch
from torch import nn
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.model import tensor_digest
from .operators import ARMS, AUDITS, SampledFreRefine

PREFIX = 'deformable_band_fre_'
MARKERS = ('_deformable_band_fre_version', '_deformable_band_fre_arm')


def is_new(name):
    return name.startswith(('fre1.', 'fre2.', 'fre3.')) and '.frequency_refine.sampling.' in name


class AdaIR(Source):
    def __init__(self, *args, configuration=PREFIX + 'deformable', source_state=None, **kwargs):
        kwargs.pop('num_experts', None)
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:
            raise ValueError(configuration)
        super().__init__(*args, configuration='bottleneck_afem_rfem_afem', **kwargs)
        if source_state is not None:
            nn.Module.load_state_dict(self, source_state, strict=True)
        self.arm, self.discarded_keys = arm, ()
        for i in (1, 2, 3):
            fre = getattr(self, f'fre{i}')
            # Same fresh condition encoder in both arms, independent of which
            # other modules have consumed the global RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + 72831 + i)
                fre.frequency_refine = SampledFreRefine(fre.frequency_refine, arm)
        self.register_buffer(MARKERS[0], torch.tensor(1))
        self.register_buffer(MARKERS[1], torch.tensor(ARMS.index(arm)))
        if source_state is not None:
            after = self.state_dict()
            if any(k not in after or not torch.equal(after[k], v) for k, v in source_state.items()):
                raise RuntimeError('Changed source tensor during function-preserving expansion')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if MARKERS[0] in self._buffers and (int(state.get(prefix + MARKERS[0], -1)) != 1 or
                int(state.get(prefix + MARKERS[1], -1)) != ARMS.index(self.arm)):
            raise RuntimeError('Wrong deformable-band native arm/version')
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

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
    groups = dict(backbone=[], retained_adapters=[], new_sampling=[])
    for name, p in net.named_parameters():
        inactive = net.is_permanently_frozen_parameter(name) or (net.arm == 'fixed' and '.sampling.offset_head.' in name)
        p.requires_grad_(not inactive)
        if inactive:
            continue
        retained = name.startswith(('fre1.', 'fre2.', 'fre3.')) or net.is_adapter_parameter(name)
        key = 'new_sampling' if is_new(name) else 'retained_adapters' if retained else 'backbone'
        groups[key].append(p)
    rates = dict(backbone=backbone_lr, retained_adapters=retained_lr, new_sampling=new_lr)
    result = [dict(name=k, params=v, lr=rates[k]) for k, v in groups.items() if v]
    ids = [id(p) for g in result for p in g['params']]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise RuntimeError('Optimizer coverage mismatch')
    return result


def initialization_record(net):
    return dict(arm=net.arm, version=1, total_parameters=sum(p.numel() for p in net.parameters()),
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        added_parameters=sum(p.numel() for n, p in net.named_parameters() if is_new(n)),
        source_components='ALL source tensors kept, including original center gates/projection and FFT/front/tail CAs',
        replacement='three FreRefine operators generalized to ONE sampled-value sum; old gate functions retained as center priors',
        original_function_at_zero_fields=True, functional_fitting=False, learned_residual_gamma=False,
        movable_positions=net.arm == 'deformable', samples_per_band=9, channel_groups=4, max_offset_feature_pixels=4.,
        original_source_tensor_digest=tensor_digest({k: v for k, v in net.state_dict().items()
            if not is_new(k) and k not in MARKERS and not k.endswith(('.point_offsets', '.center_mask'))}),
        frozen=[n for n, p in net.named_parameters() if not p.requires_grad],
        limitation='Equal stored count, not equal active parameter count or proven structure discrimination; '
                   'center-prior gates are NOT claimed removed.')
