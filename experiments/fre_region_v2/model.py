"""A/B/C keep FreRefine + trained terminal Q/K/V/project_out at all scales.

The parent is instantiated as the SOFT CONTROL, never the failed V1 proposal.
Only its forward topology/soft FFT/identity AFEM are reused. Native checkpoint
markers and parameter grouping are separate from V1; no V1 continuation.
"""
import torch
from torch import nn
from experiments.fre_region.model import AdaIR as Carrier, SoftFre
from .operators import ValuePreservingAttention, ARMS, INTERVENTIONS

VERSION = 2


class ValuePreservingFre(SoftFre):
    def __init__(self, dim, heads, bias, window, arm):
        super().__init__(dim, heads, bias)
        self.channel_cross_agg = ValuePreservingAttention(dim, heads, bias, window, arm)

    def forward(self, image, current):
        low, high = self.guided_features(image, current)
        recovery = self.frequency_refine(low, high)
        output = self.channel_cross_agg(current, recovery, low, high)
        payload, skip = output*self.para1, current*self.para2
        restored = payload+skip
        with torch.no_grad():
            rms = restored.float().square().mean().sqrt().clamp_min(1e-12)
            self.latest_frequency_stats.update(
                payload_relative_rms=(payload.float().square().mean().sqrt()/rms).detach(),
                skip_relative_rms=(skip.float().square().mean().sqrt()/rms).detach())
        return restored


class AdaIR(Carrier):
    def __init__(self, *args, arm='condition', window=8, activation_checkpoint=False, **kwargs):
        if arm not in ARMS: raise ValueError(arm)
        super().__init__(*args, arm='control', window=window, activation_checkpoint=activation_checkpoint, **kwargs)
        for i in (1, 2, 3):
            old = getattr(self, f'fre{i}')
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+2000+i)
                new = ValuePreservingFre(old.para1.shape[0], old.channel_cross_l.num_head,
                    old.channel_cross_l.q.bias is not None, window, arm)
            missing = new.load_state_dict(old.state_dict(), strict=False).missing_keys
            if any('.conditioner.' not in name for name in missing):
                raise RuntimeError(f'Unexpected carrier transfer loss: {missing}')
            setattr(self, f'fre{i}', new)
        self.arm = arm
        del self._fre_region_version, self._fre_region_arm
        self.register_buffer('_fre_region_v2_version', torch.tensor(VERSION))
        self.register_buffer('_fre_region_v2_arm', torch.tensor(ARMS.index(arm)))

    @staticmethod
    def is_new_parameter(name):
        return '.conditioner.' in name or '.band_cutoff.' in name or name.startswith('bottleneck_afem.')

    def initialize_original(self, state):
        report = super().initialize_original(state)
        report['warning'] = ('All trained FreRefine/Q/K/V/output projections and para1/para2 were retained. '
            'Soft masks still differ from official hard masks; epoch-zero validation is mandatory. '
            'Fixed/condition arms also change the relation scope; parity with official output is NOT assumed.')
        return report

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if strict and (int(state_dict.get('_fre_region_v2_version', -1)) != VERSION or
                       int(state_dict.get('_fre_region_v2_arm', -1)) != ARMS.index(self.arm)):
            raise RuntimeError('Native Fre-region V2 arm/version mismatch; V1 weights cannot resume V2')
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def set_intervention(self, mode, scales=(1, 2, 3)):
        if mode not in INTERVENTIONS or not scales or any(i not in (1, 2, 3) for i in scales):
            raise ValueError('Invalid intervention/scales')
        for i in (1, 2, 3):
            getattr(self, f'fre{i}').channel_cross_agg.intervention = mode if i in scales else 'native'

    def diagnostics(self):
        result = {}
        for i in (1, 2, 3):
            fre = getattr(self, f'fre{i}')
            values = dict(fre.latest_frequency_stats, **fre.channel_cross_agg.latest_stats)
            result.update({f'fre{i}/{key}': float(value) for key, value in values.items()})
        return result

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            new_trainable=sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and self.is_new_parameter(n)),
            arm=self.arm, window=self.window, fre_scales=['fre1', 'fre2', 'fre3'],
            retained=['FreRefine', 'terminal pretrained Q/K/V/project_out', 'para1/para2'],
            alpha={'global': '0', 'fixed': '0.5', 'condition': 'normalized 3x3 neighborhood -> window/head coefficient'}[self.arm],
            afem='one after latent; NO RFEM', backbone='original MDTA/GDFN; all active backbone unfrozen',
            note='A/B have frozen unused conditioners; total and trainable capacity are reported separately')
