"""Experimental structure-conditioned operators; no known-clean reference.

Spatial attention is over a small NEIGHBORHOOD, not over channels. Spectral
responses are real gains on complex, signed window features, not high/low
masks. Two offset grids reduce alignment dependence; they do not guarantee
artifact-free boundaries. No task ID or GT enters any of these operators.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net.model_original import LayerNorm

AUDITS = ('native', 'no_condition', 'shuffle_condition', 'uniform_spatial',
          'identity_spectral', 'bypass')


class ConditionEncoder(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.norm = LayerNorm(channels, 'WithBias')
        self.feature = nn.Conv2d(channels, width, 1)
        self.observation = nn.Conv2d(3, width, 3, padding=1)
        self.fuse = nn.Sequential(nn.Conv2d(2*width, width, 1), nn.GELU(),
                                  nn.Conv2d(width, width, 3, padding=1, groups=width))

    def forward(self, image, current):
        observed = F.interpolate(image, current.shape[-2:], mode='bilinear', align_corners=False)
        return self.fuse(torch.cat((self.feature(self.norm(current)), self.observation(observed)), 1))


class LocalAggregation(nn.Module):
    """Content matching chooses spatial neighbors; values carry current features.

All arms have ordinary current-feature Q/K. The spatial-condition switch
adds the independently encoded observation/current context to Q/K only.
Row chunks bound unfold memory, including for full-resolution evaluation.
"""
    def __init__(self, channels, width, kernel_size=3, row_chunk=32):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 != 1 or row_chunk < 1:
            raise ValueError('Positive odd neighborhood and positive row chunk required')
        self.width, self.kernel_size, self.row_chunk = width, kernel_size, row_chunk
        self.norm = LayerNorm(channels, 'WithBias')
        self.qkv = nn.Conv2d(channels, 3*width, 1)
        self.condition_qk = nn.Conv2d(width, 2*width, 1, bias=False)
        self.relative_bias = nn.Parameter(torch.zeros(kernel_size**2))
        self.log_temperature = nn.Parameter(torch.tensor(0.))

    def forward(self, current, condition=None, uniform=False):
        q, k, v = self.qkv(self.norm(current)).chunk(3, 1)
        if condition is not None:
            dq, dk = self.condition_qk(condition).chunk(2, 1)
            q, k = q+dq, k+dk
        q, k = F.normalize(q.float(), dim=1), F.normalize(k.float(), dim=1)
        v = v.float()
        batch, channels, height, width = v.shape
        kernel, pad = self.kernel_size, self.kernel_size//2
        kp, vp = F.pad(k, (pad,)*4), F.pad(v, (pad,)*4)
        valid = F.pad(v.new_ones((1, 1, height, width)), (pad,)*4)
        pieces = []
        for start in range(0, height, self.row_chunk):
            stop = min(height, start+self.row_chunk)
            unfold = lambda x: F.unfold(x[..., start:stop+2*pad, :], kernel).reshape(
                x.shape[0], x.shape[1], kernel**2, stop-start, width)
            neighbors, values = unfold(kp), unfold(vp)
            scores = (q[..., start:stop, :].unsqueeze(2)*neighbors).sum(1)
            scores = scores*self.log_temperature.clamp(-4.6,4.6).exp()+self.relative_bias[None, :, None, None]
            if uniform: scores = torch.zeros_like(scores)
            mask = unfold(valid)[:, 0] > 0
            weights = scores.masked_fill(~mask, float('-inf')).softmax(1)
            pieces.append((values*weights.unsqueeze(1)).sum(2))
        return torch.cat(pieces, -2).to(current.dtype)


class WindowSpectralRecovery(nn.Module):
    """A shared response plus a continuous, per-window conditional response.

The four response bases are NOT routed experts: all participate continuously,
and none executes an independent recovery network. Gains are bounded in
(0.5,1.5), allowing attenuation AND enhancement, with no magnitude/abs output.
"""
    def __init__(self, width, window=8, bases=4):
        super().__init__()
        if window < 2 or window % 2 or bases < 1:
            raise ValueError('Positive even window and positive basis count required')
        self.width, self.window = width, window
        self.base_response = nn.Parameter(torch.zeros(width, window, window//2+1))
        self.response_bases = nn.Parameter(torch.randn(bases, width, window, window//2+1)*.02)
        self.condition_coefficients = nn.Sequential(nn.Conv2d(2*width, width, 1), nn.GELU(),
                                                    nn.Conv2d(width, bases, 1))

    def _grid(self, value, condition, offset):
        b, c, h, w = value.shape
        n = self.window
        padding = (offset, (-w-offset)%n, offset, (-h-offset)%n)
        padded = F.pad(value, padding, mode='replicate')
        rows, cols = padded.shape[-2]//n, padded.shape[-1]//n
        patches = padded.reshape(b,c,rows,n,cols,n).permute(0,1,2,4,3,5)
        response = self.base_response[None, :, None, None]
        if condition is not None:
            context = F.pad(condition.float(), padding, mode='replicate')
            mean = F.avg_pool2d(context, n, n)
            std = (F.avg_pool2d(context.square(), n, n)-mean.square()).clamp_min(1e-6).sqrt()
            # Autocast is disabled by forward: coefficients and FFT run FP32.
            coefficients = self.condition_coefficients(torch.cat((mean,std),1)).tanh()
            response = response+torch.einsum('bmij,mcuv->bcijuv', coefficients, self.response_bases.float())
        gain = 1+.5*response.tanh()
        # On kx=0/Nyquist, real-image Fourier coefficients pair along ky.
        # Keep gains even there instead of asking irfft2 to silently project
        # an inconsistent boundary spectrum back to a real image.
        mirrored=torch.cat((gain[..., :1, :],gain[..., 1:, :].flip(-2)),-2)
        columns=torch.arange(n//2+1,device=value.device)
        gain=torch.where((columns==0)|(columns==n//2),(gain+mirrored)*.5,gain)
        spectrum = torch.fft.rfft2(patches.contiguous(), norm='ortho')
        restored = torch.fft.irfft2(spectrum*gain, s=(n,n), norm='ortho')
        restored = restored.permute(0,1,2,4,3,5).reshape(b,c,rows*n,cols*n)
        return restored[..., offset:offset+h, offset:offset+w]

    def forward(self, value, condition=None, identity=False):
        if identity: return value
        with torch.autocast(device_type=value.device.type, enabled=False):
            result = (self._grid(value.float(), condition, 0)+
                      self._grid(value.float(), condition, self.window//2))*.5
        return result.to(value.dtype)


class NewRestorationBlock(nn.Module):
    """Whole AFLB replacement. There is NO original FreModule inside this block.

Same-shaped submodules exist in B--F for initialization alignment. Inactive
conditional parameters are explicitly frozen and excluded from optimizers;
report active as well as total counts (not a parameter-matched claim).
"""
    def __init__(self, channels, width, spatial_condition, spectral_condition, window=8, row_chunk=32):
        super().__init__()
        self.spatial_condition, self.spectral_condition = spatial_condition, spectral_condition
        self.condition_encoder = ConditionEncoder(channels, width)
        self.spatial = LocalAggregation(channels, width, row_chunk=row_chunk)
        self.spectral_input = nn.Sequential(LayerNorm(channels,'WithBias'), nn.Conv2d(channels,width,1))
        self.spectral = WindowSpectralRecovery(width, window)
        self.fusion = nn.Sequential(nn.Conv2d(2*width,2*width,3,padding=1,groups=2*width),
                                    nn.GELU(), nn.Conv2d(2*width,channels,1))
        # Original AdaIR also starts its AFLB output scale at zero. This makes
        # all scratch arms share the same initial backbone function, NOT the
        # function of a trained original checkpoint.
        self.residual_scale = nn.Parameter(torch.zeros(1,channels,1,1))
        # Scratch: identity skip. Transfer: copy the source's learned para2,
        # which can be orders of magnitude smaller than one. This is an
        # interface parameter, not an old recovery branch kept in parallel.
        self.skip_scale = nn.Parameter(torch.ones(1,channels,1,1))
        self.audit_mode = 'native'
        if not (spatial_condition or spectral_condition):
            self.condition_encoder.requires_grad_(False)
        if not spatial_condition: self.spatial.condition_qk.requires_grad_(False)
        if not spectral_condition:
            self.spectral.condition_coefficients.requires_grad_(False)
            self.spectral.response_bases.requires_grad_(False)

    def forward(self, image, current):
        if self.audit_mode not in AUDITS: raise ValueError(self.audit_mode)
        if self.audit_mode == 'bypass': return current
        condition = None
        if (self.spatial_condition or self.spectral_condition) and self.audit_mode != 'no_condition':
            condition = self.condition_encoder(image,current)
            if self.audit_mode == 'shuffle_condition':
                condition = condition.roll((max(1,current.shape[-2]//2),max(1,current.shape[-1]//3)),(-2,-1))
        spatial = self.spatial(current, condition if self.spatial_condition else None,
                               uniform=self.audit_mode=='uniform_spatial')
        spectral = self.spectral(self.spectral_input(current),
            condition if self.spectral_condition else None, identity=self.audit_mode=='identity_spectral')
        return self.skip_scale*current+self.residual_scale*self.fusion(torch.cat((spatial,spectral),1))
