"""Matched L1/FFT/FFL/multiscale signed-gradient supervision, all tasks."""
import math
import torch
import torch.nn.functional as F
from experiments.frequency_loss.losses import spectral_error

ARMS = ('l1','fft','focal','structure')
SCALES = (1,2,4)
STRUCTURE_DESCRIPTION = ('mean over scales1/2/4 of RGB signed horizontal/vertical '
    'finite-difference L1 after non-overlapping average pooling; no masks, '
    'task labels, magnitude-only edges, or auxiliary model')


def structure_error(prediction,target):
    """Per-image gradient matching, retaining direction/sign in each RGB channel.

    This is a simple structure-supervision control, not a claim of a new loss
    or guaranteed separation of real texture and degradation. No output clamp.
    """
    if prediction.ndim != 4 or prediction.shape != target.shape or min(prediction.shape[-2:]) < 8:
        raise ValueError('Expected matching BCHW images with both sides >=8')
    with torch.autocast(device_type=prediction.device.type,enabled=False):
        error = prediction.float()-target.float()
        values = []
        for scale in SCALES:
            value = error if scale == 1 else F.avg_pool2d(error,scale,stride=scale)
            dx = value[...,1:]-value[...,:-1]
            dy = value[...,1:,:]-value[...,:-1,:]
            values.append(.5*(dx.abs().flatten(1).mean(1)+dy.abs().flatten(1).mean(1)))
        return torch.stack(values).mean(0)


def auxiliary_error(prediction,target,arm):
    return structure_error(prediction,target) if arm == 'structure' else spectral_error(prediction,target,arm)


def restoration_loss(prediction,target,tasks,arm,weight=0.,ramp=1.,scope='all'):
    if arm not in ARMS or scope != 'all':
        raise ValueError('Four-arm comparison applies the SAME objective to every task')
    if not math.isfinite(weight) or weight < 0 or not 0 <= ramp <= 1:
        raise ValueError('Invalid auxiliary loss coefficient/ramp')
    if len(torch.as_tensor(tasks).reshape(-1)) != len(prediction):
        raise ValueError('One task identifier per image is required for metadata only')
    pixel = (prediction.float()-target.float()).abs().mean()
    auxiliary = prediction.float().sum()*0 if arm == 'l1' else auxiliary_error(prediction,target,arm).mean()
    weighted = auxiliary*(weight*ramp)
    return pixel+weighted,dict(pixel=pixel,auxiliary=auxiliary,weighted_auxiliary=weighted)


def output_gradient_statistics(prediction,target):
    """Calibration at restored RGB only; no network gradients or model updates."""
    output=prediction.detach().float().requires_grad_(True)
    truth=target.detach().float()
    pixel=(output-truth).abs().mean()
    norm=float(torch.autograd.grad(pixel,output)[0].norm())
    result=dict(pixel=float(pixel.detach()),pixel_gradient_norm=norm)
    for arm in ARMS[1:]:
        value=auxiliary_error(output,truth,arm).mean()
        gradient=torch.autograd.grad(value,output)[0]
        result[arm]=dict(loss=float(value.detach()),gradient_norm=float(gradient.norm()),
            gradient_ratio=float(gradient.norm())/max(norm,1e-12))
    return result
