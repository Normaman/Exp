"""All-task RGB L1 + real/imaginary FFT L1, evaluated in FP32.

StarIR's released AIO script uses coefficient .1 with an UNNORMALIZED FFT.
Our norm='ortho' term is multiplied by reference_size=128: at 128x128 this
equals that convention exactly, while the strength does not grow with patch
area. Default .01 is ten times smaller than the released scratch-training
coefficient for this fine-tuning pilot. .1 remains an explicit CLI option.
No labels, masks, residual naming trick, magnitude-only loss, or FFL weights.
"""
import math
import torch
from torch.nn import functional as F


def reconstruction_loss(prediction, target, fft_weight=.01, reference_size=128):
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError('Matching BCHW tensors required')
    if not math.isfinite(fft_weight) or fft_weight < 0 or reference_size < 1:
        raise ValueError('Finite nonnegative FFT weight and positive reference size required')
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        error = prediction.float()-target.float()
        pixel = error.abs().mean()
        spectral = error.sum()*0
        if fft_weight:
            spectrum = torch.fft.fft2(error, norm='ortho')
            spectral = torch.view_as_real(spectrum).abs().mean()*reference_size
        weighted = spectral*fft_weight
        total = pixel+weighted
    if not torch.isfinite(total): raise RuntimeError('Nonfinite loss; no optimizer update allowed')
    return total, dict(pixel=pixel, fft=spectral, weighted_fft=weighted)


def output_gradient_ratio(prediction, target, fft_weight, reference_size=128):
    """Diagnostic at restored RGB only; does not backpropagate into the net."""
    with torch.enable_grad():
        p = prediction.detach().float().requires_grad_(True)
        _, parts = reconstruction_loss(p, target.detach(), fft_weight, reference_size)
        pixel = torch.autograd.grad(parts['pixel'], p, retain_graph=True)[0].norm()
        fft = torch.autograd.grad(parts['weighted_fft'], p)[0].norm()
    return fft.detach()/pixel.detach().clamp_min(1e-12)
