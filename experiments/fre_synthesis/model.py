"""Ablations for signed frequency analysis and local band correction.

All arms share the soft-band AdaIR carrier (including the bottleneck AFEM).
The only staged differences are: legacy magnitude reconstruction, signed
perfect-reconstruction bands, and signed bands plus a zero-initialized local
correction before the pretrained FreRefine synthesis.
"""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.fre_region.model import AdaIR as Carrier, SoftFre
from net.model_original import LayerNorm

ARMS = ('soft', 'signed', 'synthesis')
VERSION = 1


class SignedFre(SoftFre):
    """Complementary, real-valued Fourier bands with exact L + H = embedded."""
    def __init__(self, dim, heads, bias, in_dim=3, local_synthesis=False):
        super().__init__(dim, heads, bias, in_dim)
        self.local_synthesis = local_synthesis
        self.intervention = 'native'
        self.latest_synthesis_stats = {}
        if local_synthesis:
            hidden = max(dim // 4, 16)
            self.band_correction = nn.Sequential(
                nn.Conv2d(3 * dim, hidden, 1, bias=False),
                nn.GELU(),
                nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
                nn.GELU(),
                nn.Conv2d(hidden, 2 * dim, 1, bias=True),
            )
            self.norm_current = LayerNorm(dim, 'WithBias')
            self.norm_low = LayerNorm(dim, 'WithBias')
            self.norm_high = LayerNorm(dim, 'WithBias')
            nn.init.zeros_(self.band_correction[-1].weight)
            nn.init.zeros_(self.band_correction[-1].bias)

    def fft(self, image, n=128):
        """Use the existing learned soft cutoff, but retain the IFFT sign.

        The radial mask is conjugate-symmetric. The high band is computed as a
        residual, so reconstruction is exact up to floating-point roundoff.
        Return order remains (high, low) for compatibility with SoftFre.
        """
        embedded = self.conv1(image)
        b, _, h, w = embedded.shape
        cutoff = .06 + .12 * self.band_cutoff(F.adaptive_avg_pool2d(embedded, 1)).float().sigmoid()
        with torch.autocast(device_type=image.device.type, enabled=False):
            fy = torch.fft.fftshift(torch.fft.fftfreq(h, device=image.device)) * 2
            fx = torch.fft.fftshift(torch.fft.fftfreq(w, device=image.device)) * 2
            cy = cutoff[:, 0].reshape(b, 1, 1)
            cx = cutoff[:, 1].reshape(b, 1, 1)
            radius = ((fy[None, :, None] / cy).square() +
                      (fx[None, None, :] / cx).square() + 1e-12).sqrt()
            low_mask = ((1 - radius) / .12).sigmoid()[:, None]
            spectrum = torch.fft.fftshift(
                torch.fft.fft2(embedded.float(), norm='forward'), dim=(-2, -1))
            low_complex = torch.fft.ifft2(
                torch.fft.ifftshift(spectrum * low_mask, dim=(-2, -1)), norm='forward')
            low = low_complex.real
            high = embedded.float() - low
            reconstruction_error = (low + high - embedded.float()).abs().amax()
        self.latest_frequency_stats = dict(
            low_mask_fraction=low_mask.mean().detach(),
            cutoff_y=cy.mean().detach(), cutoff_x=cx.mean().detach(),
            band_reconstruction_max_error=reconstruction_error.detach())
        # Keep both bands in FP32 through the decomposition. Convolutions under
        # mixed precision will autocast them downstream; casting each band
        # separately here would weaken the exact-complement guarantee.
        return high, low

    def forward(self, image, current):
        low, high = self.guided_features(image, current)
        if self.local_synthesis:
            source_rms = (low.float() + high.float()).square().mean().sqrt().clamp_min(1e-12)
            context = torch.cat((self.norm_current(current),
                                 self.norm_low(low), self.norm_high(high)), dim=1)
            delta_low, delta_high = self.band_correction(context).chunk(2, dim=1)
            if self.intervention == 'off':
                delta_low = torch.zeros_like(delta_low)
                delta_high = torch.zeros_like(delta_high)
            elif self.intervention == 'shuffle':
                shifts = (max(1, delta_low.shape[-2] // 2),
                          max(1, delta_low.shape[-1] // 2))
                delta_low = delta_low.roll(shifts, dims=(-2, -1))
                delta_high = delta_high.roll(shifts, dims=(-2, -1))
            elif self.intervention != 'native':
                raise ValueError(f'Unknown local-synthesis intervention: {self.intervention}')
            low = low + delta_low
            high = high + delta_high
            with torch.no_grad():
                delta = (delta_low.float() + delta_high.float()).square().mean().sqrt()
                self.latest_synthesis_stats = dict(correction_relative_rms=(delta / source_rms).detach())
        aggregate = self.frequency_refine(low, high)
        output = self.channel_cross_agg(current, aggregate)
        return output * self.para1 + current * self.para2


class AdaIR(Carrier):
    def __init__(self, *args, arm='synthesis', activation_checkpoint=False, **kwargs):
        if arm not in ARMS:
            raise ValueError(f'arm must be one of {ARMS}, got {arm!r}')
        # Instantiate a single common soft-band carrier before adding arm-only
        # parameters; this keeps its initialization identical across arms.
        super().__init__(*args, arm='control', activation_checkpoint=activation_checkpoint, **kwargs)
        if arm in ('signed', 'synthesis'):
            for i in (1, 2, 3):
                old = getattr(self, f'fre{i}')
                replacement = SignedFre(
                    old.para1.shape[0], old.channel_cross_l.num_head,
                    old.channel_cross_l.q.bias is not None,
                    local_synthesis=(arm == 'synthesis'))
                missing = replacement.load_state_dict(old.state_dict(), strict=False).missing_keys
                expected = set(replacement.state_dict()) - set(old.state_dict())
                if set(missing) != expected:
                    raise RuntimeError(f'Unexpected signed-Fre transfer keys at fre{i}: {missing}')
                setattr(self, f'fre{i}', replacement)
        self.arm = arm
        del self._fre_region_version, self._fre_region_arm
        self.register_buffer('_fre_synthesis_version', torch.tensor(VERSION))
        self.register_buffer('_fre_synthesis_arm', torch.tensor(ARMS.index(arm)))

    @staticmethod
    def is_new_parameter(name):
        return ('.band_cutoff.' in name or '.band_correction.' in name or
                '.norm_current.' in name or '.norm_low.' in name or '.norm_high.' in name or
                name.startswith(('bottleneck_afem.', '_fre_synthesis_')))

    def initialize_original(self, state):
        report = super().initialize_original(state)
        report['warning'] = (
            'All original Fre cross-attention, FreRefine and terminal attention weights are retained. '
            'All arms use the soft-band + bottleneck-AFEM carrier. Signed bands and local corrections '
            'change the activation distribution; compare epoch-zero validation before interpreting training.')
        return report

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if strict and (int(state_dict.get('_fre_synthesis_version', -1)) != VERSION or
                       int(state_dict.get('_fre_synthesis_arm', -1)) != ARMS.index(self.arm)):
            raise RuntimeError('Native Fre-synthesis checkpoint arm/version mismatch')
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

    def set_intervention(self, mode, scales=(1, 2, 3)):
        if mode not in ('native', 'off', 'shuffle') or not scales or any(i not in (1, 2, 3) for i in scales):
            raise ValueError('Expected native/off/shuffle and one or more Fre scales')
        if self.arm != 'synthesis' and mode != 'native':
            raise ValueError('Only the synthesis arm has a local correction to intervene on')
        for i in (1, 2, 3):
            module = getattr(self, f'fre{i}')
            if self.arm == 'synthesis':
                module.intervention = mode if i in scales else 'native'

    def diagnostics(self):
        values = {}
        for i in (1, 2, 3):
            module = getattr(self, f'fre{i}')
            for key, value in module.latest_frequency_stats.items():
                values[f'fre{i}/{key}'] = float(value)
            if self.arm == 'synthesis':
                for key, value in module.latest_synthesis_stats.items():
                    values[f'fre{i}/{key}'] = float(value)
        return values

    def parameter_summary(self):
        return dict(
            total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            new_trainable=sum(p.numel() for n, p in self.named_parameters()
                              if p.requires_grad and self.is_new_parameter(n)),
            arm=self.arm, changed_scales=['fre1', 'fre2', 'fre3'],
            decomposition=('soft complementary masks + absolute IFFT' if self.arm == 'soft'
                           else 'soft complementary masks + signed low and residual high'),
            local_correction=self.arm == 'synthesis',
            retained=['original cross_l/cross_h', 'original FreRefine',
                      'original terminal cross_agg', 'original para1/para2'],
            carrier='soft frequency bands + one identity-initialized AFEM after latent; no RFEM',
            backbone='original AdaIR encoder/latent/decoder MDTA and GDFN; all active weights trainable')
