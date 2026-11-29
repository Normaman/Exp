"""Image-domain, invertible detail coordinates; no GT/task IDs at inference.

Haar orientations are coordinate axes, NOT texture/degradation classes. The
signed transfer coefficients below are NOT calibrated clean confidence.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net.model_original import LayerNorm

AUDITS = ('native', 'bypass', 'no_anchor', 'no_regeneration', 'mean_transfer', 'shuffle_transfer')


def haar_analysis(image):
    if image.ndim != 4 or image.shape[-2] % 2 or image.shape[-1] % 2:
        raise ValueError('Haar analysis requires even BCHW images')
    a, b = image[..., ::2, ::2], image[..., ::2, 1::2]
    c, d = image[..., 1::2, ::2], image[..., 1::2, 1::2]
    return (a+b+c+d)/2, torch.cat(((-a-b+c+d)/2, (-a+b-c+d)/2, (a-b-c+d)/2), 1)


def haar_synthesis(low, detail):
    if low.ndim != 4 or detail.shape != (low.shape[0], low.shape[1]*3, *low.shape[-2:]):
        raise ValueError('Low/detail Haar coordinates differ')
    lh, hl, hh = detail.chunk(3, 1)
    pixels = ((low-lh-hl+hh)/2, (low-lh+hl-hh)/2,
              (low+lh-hl-hh)/2, (low+lh+hl+hh)/2)
    return F.pixel_shuffle(torch.stack(pixels, 2).flatten(1, 2), 2)


class LocalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.norm = LayerNorm(channels, 'WithBias')
        self.spatial = nn.Conv2d(channels, channels, 5, padding=2*dilation,
                                 dilation=dilation, groups=channels)
        self.expand = nn.Conv2d(channels, 2*channels, 1)
        self.project = nn.Conv2d(2*channels, channels, 1)

    def forward(self, x):
        return x + self.project(F.gelu(self.expand(F.gelu(self.spatial(self.norm(x))))))


class DetailReconstruction(nn.Module):
    """Two matched-size arms with the SAME available inputs and conditioning.

    anchored: dh = a * (observed_detail - current_detail) + learned regeneration
    local:    dh = a * local_scale + learned regeneration

    `local` is an ordinary locally predicted correction, not a frozen baseline.
    Both arms have identical parameter counts and zero-output initialization.
    a=tanh(logit) is signed, can also strengthen cancellation, NOT confidence.
    Regeneration can create details absent from BOTH image candidates.
    No GT map, task label, semantic mask, expert, auxiliary/teacher loss.
    """
    def __init__(self, encoder_channels, decoder_channels, arm, width=32):
        super().__init__()
        if arm not in ('local', 'anchored') or width < 4:
            raise ValueError('Choose local/anchored and width>=4')
        self.arm, self.audit_mode = arm, 'native'
        self.collect_diagnostics, self.last_diagnostics = False, {}
        self.encoder_norm = LayerNorm(encoder_channels, 'WithBias')
        self.decoder_norm = LayerNorm(decoder_channels, 'WithBias')
        self.context = nn.Conv2d(encoder_channels+decoder_channels, width, 1)
        self.embed = nn.Conv2d(width+27, width, 1)
        self.body = nn.Sequential(LocalBlock(width, 1), LocalBlock(width, 2))
        self.readout = nn.Conv2d(width, 18, 1)
        nn.init.zeros_(self.readout.weight); nn.init.zeros_(self.readout.bias)

    def forward(self, observed, current, encoder, decoder):
        if self.audit_mode not in AUDITS or observed.shape != current.shape or observed.shape[1] != 3:
            raise ValueError('Known audit and aligned RGB images required')
        if encoder.shape[0] != observed.shape[0] or encoder.shape[-2:] != observed.shape[-2:] or decoder.shape[-2:] != observed.shape[-2:]:
            raise ValueError('Require full-resolution encoder/decoder features')
        if self.audit_mode == 'bypass':
            self.last_diagnostics = {}
            return current
        _, dx = haar_analysis(observed.float())
        low, dy = haar_analysis(current.float())
        # Stop gradients through normalization ONLY, never through the native
        # restoration/value path. Scaling cannot be optimized to hide error.
        scale = F.avg_pool2d((dx.square()+dy.square()).detach(), 5, 1, 2).clamp_min(1e-6).sqrt()
        e = F.avg_pool2d(self.encoder_norm(encoder), 2)
        d = F.avg_pool2d(self.decoder_norm(decoder), 2)
        context = self.context(torch.cat((e, d), 1))
        descriptors = torch.cat((dx/scale, dy/scale, (dx-dy)/scale), 1)
        logits, regeneration = self.readout(self.body(self.embed(torch.cat((context, descriptors), 1)))).float().chunk(2, 1)
        transfer = logits.tanh()
        if self.audit_mode == 'mean_transfer':
            transfer = transfer.mean((-2, -1), keepdim=True).expand_as(transfer)
        elif self.audit_mode == 'shuffle_transfer':
            h, w = transfer.shape[-2:]
            transfer = transfer.roll((max(1, h//2), max(1, w//3)), (-2, -1))
        anchor = transfer * ((dx-dy) if self.arm == 'anchored' else scale)
        regenerated = .5*scale*regeneration.tanh()
        if self.audit_mode == 'no_anchor': anchor = torch.zeros_like(anchor)
        if self.audit_mode == 'no_regeneration': regenerated = torch.zeros_like(regenerated)
        change = anchor + regenerated
        # Return an additive zero-LL update: no analysis/synthesis rounding in
        # the untouched RGB path, and exact equality to source at step zero.
        correction = haar_synthesis(torch.zeros_like(low), change)
        if self.collect_diagnostics:
            rms = lambda t: t.detach().square().mean().sqrt()
            self.last_diagnostics = dict(transfer_abs_mean=transfer.detach().abs().mean(),
                transfer_spatial_std=transfer.detach().std((-2, -1), unbiased=False).mean(),
                anchor_rms=rms(anchor), regeneration_rms=rms(regenerated),
                rgb_correction_rms=rms(correction),
                correction_to_native_residual_rms=rms(correction)/rms(current-observed).clamp_min(1e-8))
        return current + correction
