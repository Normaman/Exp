"""StarIR-inspired interaction INSIDE restoration updates, not a reproduction.

References are observed RGB and encoder features, NOT known-clean features.
Update gates are signed learned coefficients, not degradation confidence.
Original sublayers survive as a pretrained proposal; their update is changed.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net.model_original import LayerNorm

AUDITS = ('native', 'bypass', 'no_reference', 'shuffle_reference', 'identity_filter',
          'no_spatial_gate', 'mean_gate', 'no_regeneration')


class WindowResponse(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        if mode not in ('local', 'spectral'): raise ValueError(mode)
        self.mode = mode
        self.delta = nn.Parameter(torch.zeros(channels, 1, 1, 8, 5) if mode == 'spectral'
                                  else torch.zeros(channels, 1, 7, 7))

    def forward(self, value, bypass=False):
        if bypass: return value
        with torch.autocast(device_type=value.device.type, enabled=False):
            x = value.float()
            if self.mode == 'local':
                correction = F.conv2d(x, self.delta.float(), padding=3, groups=x.shape[1])
            else:
                b, c, h, w = x.shape
                x = F.pad(x, (0, (-w)%8, 0, (-h)%8), mode='replicate')
                rows, cols = x.shape[-2]//8, x.shape[-1]//8
                patches = x.reshape(b,c,rows,8,cols,8).permute(0,1,2,4,3,5).contiguous()
                spectrum = torch.fft.rfft2(patches, norm='ortho')
                delta = torch.fft.irfft2(spectrum*self.delta.float(), s=(8,8), norm='ortho')
                correction = delta.permute(0,1,2,4,3,5).reshape(b,c,rows*8,cols*8)[...,:h,:w]
        return value + correction.to(value.dtype)


class ObservationReference(nn.Module):
    """One reference per stage, computed once; no third encoder or clean map."""
    def __init__(self, channels, width):
        super().__init__()
        self.norm = LayerNorm(channels, 'WithBias')
        self.encoder = nn.Conv2d(channels, width, 1)
        self.rgb = nn.Conv2d(3, width, 3, padding=1)
        self.fuse = nn.Conv2d(2*width, width, 1)

    def forward(self, image, feature):
        observed = F.interpolate(image, feature.shape[-2:], mode='bilinear', align_corners=False)
        return self.fuse(torch.cat((self.encoder(self.norm(feature)), self.rgb(observed)), 1))


class UpdateCalibration(nn.Module):
    """Change the WHOLE original block update at each channel/location.

    u = old_block(x) - x; output = old_block(x) + tanh(g)*u + r.
    This can suppress a harmful proposed update or strengthen a useful one.
    r is independently generated, not restricted to copying observations.
    Zero readout makes the initial output EXACTLY old_block(x), no fitting.
    """
    def __init__(self, channels, width, mode):
        super().__init__()
        self.norm_current = LayerNorm(channels, 'WithBias')
        self.norm_update = LayerNorm(channels, 'WithBias')
        self.to_hidden = nn.Conv2d(2*channels+width, 2*width, 1)
        self.local = nn.Conv2d(2*width, 2*width, 3, padding=1, groups=2*width)
        self.filter = WindowResponse(width, mode)
        self.frequency_norm = LayerNorm(width, 'WithBias')
        self.spatial = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.channel = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width, 1))
        self.readout = nn.Conv2d(width, 2*channels, 1)
        nn.init.zeros_(self.readout.weight); nn.init.zeros_(self.readout.bias)
        self.audit_mode = 'native'
        self.collect_diagnostics, self.last_diagnostics = False, {}

    def forward(self, current, native, reference):
        if self.audit_mode not in AUDITS or current.shape != native.shape:
            raise ValueError('Known mode and equal-shape residual block required')
        if self.audit_mode == 'bypass':
            self.last_diagnostics = {}
            return native
        if reference.shape[0] != current.shape[0] or reference.shape[-2:] != current.shape[-2:]:
            raise ValueError('Reference must align spatially')
        if self.audit_mode == 'no_reference': reference = torch.zeros_like(reference)
        elif self.audit_mode == 'shuffle_reference':
            h,w = reference.shape[-2:]
            reference = reference.roll((max(1,h//2),max(1,w//3)),(-2,-1))
        update = native-current
        q,v = self.local(self.to_hidden(torch.cat((self.norm_current(current),
            self.norm_update(update),reference),1))).chunk(2,1)
        frequency = self.frequency_norm(self.filter(q, self.audit_mode == 'identity_filter'))
        spatial = v if self.audit_mode == 'no_spatial_gate' else v*self.spatial(v).sigmoid()
        mixed = frequency*spatial
        mixed = mixed*(1+self.channel(mixed).tanh())
        gate,regenerate = self.readout(mixed).float().chunk(2,1)
        gate = gate.tanh()
        if self.audit_mode == 'mean_gate': gate = gate.mean((-2,-1),keepdim=True).expand_as(gate)
        # Normalize only the new reconstruction's scale, with no gradient
        # through the denominator; the original value/update path stays live.
        scale = update.detach().float().square().mean(1,keepdim=True).clamp_min(1e-6).sqrt()
        reconstruction = .1*scale*regenerate.tanh()
        if self.audit_mode == 'no_regeneration': reconstruction = torch.zeros_like(reconstruction)
        correction = gate*update.float()+reconstruction
        if self.collect_diagnostics:
            rms = lambda t:t.detach().float().square().mean().sqrt()
            self.last_diagnostics = dict(gate_abs_mean=gate.detach().abs().mean(),
                gate_spatial_std=gate.detach().std((-2,-1),unbiased=False).mean(),
                original_update_rms=rms(update), calibrated_delta_rms=rms(gate*update.float()),
                reconstruction_rms=rms(reconstruction), correction_rms=rms(correction))
        return native+correction.to(native.dtype)
