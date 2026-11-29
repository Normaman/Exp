"""Original AdaIR backbone, NO inherited Star/TKSA/experts/RGB branch.

Common carrier: all-scale soft bands; one identity-initialized AFEM AFTER
latent, BEFORE fre1. RFEM is not enabled. New arms replace both FreRefine
and final channel_cross_agg at ALL THREE scales, independently parameterized.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from net.model_original import AdaIR as Original, FreModule
from experiments.bottleneck_afem.operators import IdentityAdaptiveFrequency
from .operators import CooperativeAggregation, ARMS, INTERVENTIONS

VERSION = 1


class SoftFre(FreModule):
    def __init__(self, dim, num_heads, bias, in_dim=3):
        super().__init__(dim, num_heads, bias, in_dim)
        # These original parameters are unused by the actual forward path.
        del self.conv, self.score_gen, self.rate_conv
        hidden = max(dim//8, 8)
        self.band_cutoff = nn.Sequential(nn.Conv2d(dim, hidden, 1, bias=False), nn.GELU(),
                                         nn.Conv2d(hidden, 2, 1))
        nn.init.zeros_(self.band_cutoff[-1].weight)
        nn.init.zeros_(self.band_cutoff[-1].bias)
        self.latest_frequency_stats = {}

    def fft(self, image, n=128):
        embedded = self.conv1(image)
        b, _, h, w = embedded.shape
        cutoff = .06 + .12*self.band_cutoff(F.adaptive_avg_pool2d(embedded, 1)).float().sigmoid()
        with torch.autocast(device_type=image.device.type, enabled=False):
            fy = torch.fft.fftshift(torch.fft.fftfreq(h, device=image.device))*2
            fx = torch.fft.fftshift(torch.fft.fftfreq(w, device=image.device))*2
            cy, cx = cutoff[:, 0].reshape(b, 1, 1), cutoff[:, 1].reshape(b, 1, 1)
            radius = ((fy[None, :, None]/cy).square() + (fx[None, None, :]/cx).square()+1e-12).sqrt()
            mask = ((1-radius)/.12).sigmoid()[:, None]
            spectrum = torch.fft.fftshift(torch.fft.fft2(embedded.float(), norm='forward'), dim=(-2, -1))
            def invert(weight):
                return torch.fft.ifft2(torch.fft.ifftshift(spectrum*weight, dim=(-2, -1)), norm='forward').abs().to(embedded.dtype)
            high, low = invert(1-mask), invert(mask)
        self.latest_frequency_stats = dict(low_mask_fraction=mask.mean().detach(),
                                           cutoff_y=cy.mean().detach(), cutoff_x=cx.mean().detach())
        return high, low

    def guided_features(self, image, current):
        image = F.interpolate(image, current.shape[-2:], mode='bilinear', align_corners=False)
        high, low = self.fft(image)
        return self.channel_cross_h(low, current), self.channel_cross_l(high, current)

    def forward(self, image, current):
        low, high = self.guided_features(image, current)
        output = self.channel_cross_agg(current, self.frequency_refine(low, high))
        return output*self.para1 + current*self.para2


class RegionalFre(SoftFre):
    def __init__(self, dim, num_heads, bias, window=8, arm='proposal'):
        super().__init__(dim, num_heads, bias)
        del self.frequency_refine, self.channel_cross_agg
        self.cooperative = CooperativeAggregation(dim, num_heads, window, arm, bias)

    def forward(self, image, current):
        low, high = self.guided_features(image, current)
        output = self.cooperative(current, low, high)
        return output*self.para1 + current*self.para2


class AdaIR(Original):
    def __init__(self, *args, arm='proposal', window=8, activation_checkpoint=False, **kwargs):
        if arm not in ARMS: raise ValueError(arm)
        super().__init__(*args, **kwargs)
        if not self.decoder: raise ValueError('Fre regional experiments require decoder=True')
        self.arm, self.window, self.activation_checkpoint = arm, window, activation_checkpoint
        # Created AFTER the entire original backbone, so equal seeds preserve
        # identical original backbone initialization across experimental arms.
        for i in (1, 2, 3):
            old = getattr(self, f'fre{i}')
            options = (old.para1.shape[0], old.channel_cross_l.num_head, old.channel_cross_l.q.bias is not None)
            # Extra modules in one arm must not change another scale's shared
            # cutoff initialization or consume the caller's backbone RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+1000+i)
                new = SoftFre(*options) if arm == 'control' else RegionalFre(*options, window=window, arm=arm)
            shared = {k: v for k, v in old.state_dict().items() if k in new.state_dict()}
            new.load_state_dict(shared, strict=False)
            setattr(self, f'fre{i}', new)
        self.bottleneck_afem = IdentityAdaptiveFrequency(self.fre1.para1.shape[0])
        self.register_buffer('_fre_region_version', torch.tensor(VERSION))
        self.register_buffer('_fre_region_arm', torch.tensor(ARMS.index(arm)))

    def _stage(self, stage, value):
        for block in stage:
            value = checkpoint(block, value, use_reentrant=False) if self.activation_checkpoint and self.training and torch.is_grad_enabled() else block(value)
        return value

    def forward(self, image, noise_emb=None):
        e1 = self._stage(self.encoder_level1, self.patch_embed(image))
        e2 = self._stage(self.encoder_level2, self.down1_2(e1))
        e3 = self._stage(self.encoder_level3, self.down2_3(e2))
        latent = self.bottleneck_afem(self._stage(self.latent, self.down3_4(e3)))
        latent = self.fre1(image, latent)
        d3 = self._stage(self.decoder_level3, self.reduce_chan_level3(torch.cat((self.up4_3(latent), e3), 1)))
        d3 = self.fre2(image, d3)
        d2 = self._stage(self.decoder_level2, self.reduce_chan_level2(torch.cat((self.up3_2(d3), e2), 1)))
        d2 = self.fre3(image, d2)
        d1 = self._stage(self.decoder_level1, torch.cat((self.up2_1(d2), e1), 1))
        return self.output(self._stage(self.refinement, d1)) + image

    @staticmethod
    def is_new_parameter(name):
        return '.cooperative.' in name or '.band_cutoff.' in name or name.startswith('bottleneck_afem.')

    def initialize_original(self, state):
        """Explicit whitelist, never silently drop historical model adapters."""
        expected = Original().state_dict()
        if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in expected):
            raise RuntimeError('Initialization requires exact ORIGINAL AdaIR weights, not an old modified experiment')
        own = self.state_dict()
        copied = {k: v for k, v in state.items() if k in own}
        missing = self.load_state_dict(copied, strict=False).missing_keys
        invalid = [k for k in missing if not self.is_new_parameter(k) and not k.startswith('_fre_region_')]
        if invalid: raise RuntimeError(f'Unexpected missing initialization weights: {invalid}')
        return dict(copied_tensors=len(copied), removed_original_tensors=sorted(set(state)-set(copied)),
                    new_tensors=missing, warning='Replacement is NOT function-equivalent to pretrained Fre; inspect epoch-zero validation')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if strict and (int(state_dict.get('_fre_region_version', -1)) != VERSION or
                       int(state_dict.get('_fre_region_arm', -1)) != ARMS.index(self.arm)):
            raise RuntimeError('Native Fre-region arm/version mismatch')
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def set_intervention(self, mode):
        if mode not in INTERVENTIONS: raise ValueError(mode)
        if self.arm == 'control' and mode != 'native': raise ValueError('Control has no cooperative aggregation')
        for i in (1, 2, 3):
            if self.arm != 'control': getattr(self, f'fre{i}').cooperative.intervention = mode

    def diagnostics(self):
        result = {}
        for i in (1, 2, 3):
            fre = getattr(self, f'fre{i}')
            result.update({f'fre{i}/{k}': float(v) for k, v in fre.latest_frequency_stats.items()})
            if self.arm != 'control':
                result.update({f'fre{i}/{k}': float(v) for k, v in fre.cooperative.latest_stats.items()})
        return result

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
                    trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    new_trainable=sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and self.is_new_parameter(n)),
                    arm=self.arm, window=self.window, fre_scales=['fre1', 'fre2', 'fre3'],
                    afem='one, after latent before fre1; NO RFEM',
                    backbone='original MDTA/GDFN, all active parameters unfrozen; NO Star/TKSA/experts',
                    replaced=[] if self.arm == 'control' else ['FreRefine', 'channel_cross_agg'])
