"""No task-conditioned losses. Real/imaginary FFT loss is not magnitude-only."""
import math
import torch


def reconstruction_loss(prediction, target, fft_weight=0., reference_size=128):
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError('Matching BCHW predictions/targets required')
    if not math.isfinite(fft_weight) or fft_weight<0 or reference_size<1:
        raise ValueError('Finite nonnegative FFT weight and positive reference size required')
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        error=prediction.float()-target.float()
        pixel=error.abs().mean()
        spectral=(torch.view_as_real(torch.fft.fft2(error,norm='ortho')).abs().mean()*reference_size
                  if fft_weight else error.sum()*0)
        total=pixel+fft_weight*spectral
    if not torch.isfinite(total):raise RuntimeError('Nonfinite reconstruction loss')
    return total,dict(pixel=pixel,fft=spectral,weighted_fft=fft_weight*spectral)
