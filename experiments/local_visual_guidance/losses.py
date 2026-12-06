"""Task-blind correction-magnitude proxy; no oracle input at inference."""
import torch
from torch.nn import functional as F


def target_demand(image,target,size,tau=.05):
    if image.shape!=target.shape or image.ndim!=4 or tau<=0:
        raise ValueError('Aligned image pairs and positive fixed tau required')
    with torch.no_grad(),torch.autocast(device_type=image.device.type,enabled=False):
        # abs BEFORE area reduction: averaging images first would cancel noise
        # and falsely label high-noise regions as low correction demand.
        error=(image.float()-target.float()).abs().mean(1,keepdim=True)
        error=F.interpolate(error,size=size,mode='area')
        return error/(error+tau)


def demand_loss(net,image,target,tau=.05):
    logits=net.bottleneck_enhancer.afem.last_logits
    if logits is None:
        raise RuntimeError('Model forward must generate the deployed demand map first')
    with torch.autocast(device_type=image.device.type,enabled=False):
        reference=target_demand(image,target,logits.shape[-2:],tau)
        return F.l1_loss(logits.float().sigmoid(),reference)


@torch.no_grad()
def demand_metrics(net,image,target,tau=.05):
    logits=net.bottleneck_enhancer.afem.last_logits
    with torch.autocast(device_type=image.device.type,enabled=False):
        prediction=logits.float().sigmoid()
        reference=target_demand(image,target,logits.shape[-2:],tau)
        p=prediction.flatten(1);t=reference.flatten(1)
        p=p-p.mean(1,keepdim=True);t=t-t.mean(1,keepdim=True)
        pn=p.square().sum(1).sqrt();tn=t.square().sum(1).sqrt()
        valid=(pn>1e-6)&(tn>1e-6)
        correlation=(p*t).sum(1)/(pn*tn).clamp_min(1e-12)
        return dict(demand_mae=float((prediction-reference).abs().mean()),
            target_demand_mean=float(reference.mean()),
            target_demand_spatial_std=float(reference.std((-2,-1),unbiased=False).mean()),
            demand_pearson=float(correlation[valid].mean()) if valid.any() else 0.,
            demand_pearson_valid_fraction=float(valid.float().mean()))
