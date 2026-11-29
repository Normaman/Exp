"""FP32 complex spectral L1 and focal spectral error, retaining phase.

References: MIMO-UNet/FocalNet dual-domain L1; Jiang et al., Focal Frequency
Loss (ICCV 2021). Focal weights are per image/channel and stop-gradient.
FFT normalization is orthonormal; weights are calibrated, not copied from
papers with different FFT conventions. Unweighted spectral L2 equals MSE.
"""
import torch

ARMS = ('l1','fft','focal')


def spectral_error(prediction, target, kind):
    if prediction.ndim != 4 or prediction.shape != target.shape:
        raise ValueError('Expected matching BCHW images')
    if kind not in ('fft','focal'):
        raise ValueError(kind)
    with torch.autocast(device_type=prediction.device.type,enabled=False):
        difference = torch.fft.fft2(prediction.float()-target.float(),norm='ortho')
        if kind == 'fft':
            # The real/imaginary L1 convention is shared with MIMO-UNet.
            return torch.view_as_real(difference).abs().flatten(1).mean(1)
        power = difference.real.square()+difference.imag.square()
        with torch.no_grad():
            magnitude = power.detach().sqrt()
            weights = magnitude/magnitude.amax(dim=(-2,-1),keepdim=True).clamp_min(1e-12)
        return (weights*power).flatten(1).mean(1)


def restoration_loss(prediction,target,tasks,arm,weight=0.,ramp=1.,scope='rain_noise'):
    if arm not in ARMS or scope not in ('rain_noise','all'):
        raise ValueError('Unsupported arm/task scope')
    if weight < 0 or not 0 <= ramp <= 1:
        raise ValueError('Invalid spectral weight/ramp')
    pixel = (prediction.float()-target.float()).abs().flatten(1).mean(1)
    task = torch.as_tensor(tasks,device=prediction.device).reshape(-1)
    if len(task) != len(pixel):
        raise ValueError('One task ID per image is required')
    mask = torch.ones_like(task,dtype=torch.bool) if scope == 'all' else ((task == 1)|(task == 3))
    # Preserve the full-batch denominator and avoid FFT work on other tasks.
    auxiliary = prediction.float().sum()*0.
    if arm != 'l1' and mask.any():
        auxiliary = spectral_error(prediction[mask],target[mask],arm).sum()/len(pixel)
    l1 = pixel.mean()
    weighted = auxiliary*(weight*ramp)
    return l1+weighted,dict(pixel=l1,spectral=auxiliary,weighted_spectral=weighted,
                          selected_fraction=mask.float().mean())


def output_gradient_statistics(prediction,target):
    """Calibration only: gradients at restored RGB, never update model weights."""
    output = prediction.detach().float().requires_grad_(True)
    gt = target.detach().float()
    pixel = (output-gt).abs().mean()
    pixel_grad = torch.autograd.grad(pixel,output)[0]
    base = float(pixel_grad.norm())
    result = {'pixel':float(pixel.detach()),'pixel_gradient_norm':base}
    for kind in ('fft','focal'):
        loss = spectral_error(output,gt,kind).mean()
        grad = torch.autograd.grad(loss,output)[0]
        result[kind] = dict(loss=float(loss.detach()),gradient_norm=float(grad.norm()),
                            gradient_ratio=float(grad.norm())/max(base,1e-12))
    return result
