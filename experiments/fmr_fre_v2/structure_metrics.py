"""Fixed input/GT region proxies for diagnosis, never supervision or routing.

These masks do not identify semantic clean/rain regions. Keep = strong GT
gradients whose input gradient discrepancy is relatively small; affected =
large input pixel error. Region definitions never depend on model output.
"""
from functools import wraps
import torch
from torch.nn import functional as F


def fp32_metric(function):
    @wraps(function)
    def wrapped(image,*args,**kwargs):
        with torch.autocast(device_type=image.device.type,enabled=False):
            return function(image.float(),*args,**kwargs)
    return wrapped


@fp32_metric
def derivatives(image):
    gray = image.float().mean(1, keepdim=True)
    kernel = gray.new_tensor([[[-1.,0,1],[-2,0,2],[-1,0,1]],
                              [[-1.,-2,-1],[0,0,0],[1,2,1]]])[:, None]/8
    return F.conv2d(F.pad(gray,(1,1,1,1),mode="replicate"),kernel)


@fp32_metric
def fixed_regions(image, target):
    if image.shape[0] != 1 or image.shape != target.shape:
        raise ValueError("Region diagnosis expects one paired image")
    grad = derivatives(target)
    strength = grad.square().sum(1,keepdim=True).sqrt()
    # Flat images should not be labeled as structure merely by >= zero ties.
    edge = (strength >= strength.quantile(.7)) & (strength > 1e-6)
    mismatch = (derivatives(image)-grad).abs().mean(1,keepdim=True)
    keep = edge & (mismatch <= mismatch[edge].median()) if edge.any() else edge
    error = (image-target.float()).abs().mean(1,keepdim=True)
    return dict(keep=keep, affected=error >= error.quantile(.7),
                flat=strength <= strength.quantile(.3)), grad


@fp32_metric
def region_metrics(prediction, target, regions, clean_grad):
    pred = prediction.float().clamp(0,1)
    grad_error = (derivatives(pred)-clean_grad.float()).abs().mean(1,keepdim=True)
    error = (pred-target.float()).square().mean(1,keepdim=True)
    values = (("keep_gradient_mae",grad_error,"keep"),
              ("affected_pixel_mse",error,"affected"),("flat_pixel_mse",error,"flat"))
    return {name:float(value[regions[mask]].mean()) for name,value,mask in values if regions[mask].any()}

