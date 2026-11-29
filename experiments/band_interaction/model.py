import math
import torch
from torch import nn
from experiments.spatial_frequency.model import AdaIR as DualCarrier, SCALES
from .operators import BandRefine

ARMS = ('control', 'intra', 'inter')
MARKERS = ('_band_interaction_arm', '_band_interaction_version', '_band_progress')
PREFIXES = tuple(f'{s}.legacy.frequency_refine.' for s in SCALES)


class AdaIR(DualCarrier):
    def __init__(self, *args, configuration='band_interaction_inter', **kwargs):
        arm = configuration.removeprefix('band_interaction_')
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(*args, configuration='spatial_frequency_dual', **kwargs)
        DualCarrier.set_fusion_progress(self, 1.)
        self._carrier_keys = frozenset(self.state_dict())
        self.band_arm = arm
        if arm != 'control':
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+73419)
                for name in SCALES:
                    module = getattr(self, name).legacy
                    module.frequency_refine = BandRefine(module.frequency_refine, module.channel_cross_l.num_head, cross=arm=='inter')
        self.register_buffer(MARKERS[0], torch.tensor(ARMS.index(arm)))
        self.register_buffer(MARKERS[1], torch.tensor(1))
        self.register_buffer(MARKERS[2], torch.tensor(1. if arm=='control' else 0.))
        self.set_fusion_progress(float(self._band_progress))

    def set_fusion_progress(self, value):
        if not hasattr(self, 'band_arm'):
            return DualCarrier.set_fusion_progress(self, value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Invalid band migration')
        # The already trained outer spatial/frequency fusion is always enabled.
        DualCarrier.set_fusion_progress(self, 1.)
        value = float(torch.tensor(1. if self.band_arm=='control' else value))
        self._band_progress.fill_(value)
        if self.band_arm != 'control':
            for name in SCALES:
                getattr(self, name).legacy.frequency_refine.progress = value

    @property
    def fully_fused(self):
        return self.band_arm == 'control' or float(self._band_progress) == 1.

    def set_audit_mode(self, mode):
        selected = SCALES
        if ':' in mode:
            scale, mode = mode.split(':', 1)
            if scale not in SCALES:
                raise ValueError('Unknown audit scale')
            selected = (scale,)
        if mode not in ('native', 'legacy', 'no_exchange', 'shuffle_reference', 'uniform_attention',
                        'no_low_to_high', 'no_high_to_low'):
            raise ValueError('Unknown band intervention')
        if self.band_arm != 'control':
            for name in SCALES:
                getattr(self, name).legacy.frequency_refine.audit_mode = mode if name in selected else 'native'

    def is_adapter_parameter(self, name):
        return (DualCarrier.is_adapter_parameter(self, name)
                or name.startswith(tuple(p+x for p in PREFIXES for x in ('intra.', 'exchange.'))))

    def is_permanently_frozen_parameter(self, name):
        return DualCarrier.is_permanently_frozen_parameter(self, name) or name.startswith(tuple(p+'legacy.' for p in PREFIXES))

    def allowed_missing_from_original(self):
        return MARKERS + tuple(p+x for p in PREFIXES for x in ('intra.', 'exchange.'))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = dict(state_dict)
        if MARKERS[0] in state:
            if set(state) != set(self.state_dict()) or int(state[MARKERS[0]]) != ARMS.index(self.band_arm):
                raise RuntimeError('Wrong or incomplete band-interaction checkpoint')
        else:
            if strict or set(state) != self._carrier_keys:
                raise RuntimeError('Initialization needs the complete trained three-scale dual carrier')
            if self.band_arm != 'control':
                for key in list(state):
                    for prefix in PREFIXES:
                        if key.startswith(prefix):
                            value = state.pop(key)
                            state[prefix+'legacy.'+key[len(prefix):]] = value
                            if key.startswith(prefix+'proj.'):
                                state[key] = value.clone()
                            break
        return nn.Module.load_state_dict(self, state, strict=strict, assign=assign)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if (int(state_dict.get(prefix+'_spatial_frequency_arm', -1)) != 3
                or int(state_dict.get(prefix+'_spatial_frequency_version', 0)) != 1
                or float(state_dict.get(prefix+'_fusion_progress', -1)) != 1.):
            raise RuntimeError('Carrier must retain fully enabled dual fusion')
        if prefix+MARKERS[0] in state_dict:
            if int(state_dict[prefix+MARKERS[0]]) != ARMS.index(self.band_arm) or int(state_dict.get(prefix+MARKERS[1], 0)) != 1:
                raise RuntimeError('Band version/arm mismatch')
        nn.Module._load_from_state_dict(self, state_dict, prefix, *args, **kwargs)
        self.set_fusion_progress(float(self._band_progress))

    def adapter_diagnostics(self):
        result = DualCarrier.adapter_diagnostics(self)
        result['band_migration_progress'] = self._band_progress.detach()
        return result
