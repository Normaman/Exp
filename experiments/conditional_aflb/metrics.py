"""GT-defined validation diagnostics, NEVER deployed conditions or losses.

Masks use fixed gray-gradient quantiles and input/GT discrepancies. These are
operational region proxies, not semantic truth about rain versus structure.
Missing/empty regions stay missing; report support rather than invent zeros.
"""
import torch
from torch.nn import functional as F


@torch.no_grad()
def region_statistics(prediction,target,observed,task):
    gy,gx=torch.gradient(target.mean(1),dim=(-2,-1))
    energy=(gy.square()+gx.square()).sqrt()
    bounds=torch.quantile(energy.flatten(1),energy.new_tensor([.25,.75]),dim=1)
    flat=energy<=bounds[0,:,None,None];texture=energy>bounds[1,:,None,None]
    error=(prediction-target).square().mean(1)
    dy,dx=torch.gradient(prediction-target,dim=(-2,-1))
    gradient_error=(dy.square()+dx.square()).mean(1)
    measures=dict(flat_mse=(error,flat),texture_mse=(error,texture),
                  texture_gradient_mse=(gradient_error,texture))
    if task=='derain':
        discrepancy=(observed-target).abs().amax(1)
        near=F.avg_pool2d((discrepancy<=2/255.)[:,None].float(),3,1,1)[:,0]>=1.
        measures.update(near_clean_structure_mse=(error,texture&near),
                        rain_affected_mse=(error,discrepancy>4/255.))
    result={}
    for name,(values,mask) in measures.items():
        pixels=mask.flatten(1).sum(1);valid=pixels>0
        if valid.any():
            means=(values*mask).flatten(1).sum(1)/pixels.clamp_min(1)
            result[name]=dict(error_sum=float(means[valid].sum()),images=int(valid.sum()),pixels=int(pixels.sum()))
    return result
