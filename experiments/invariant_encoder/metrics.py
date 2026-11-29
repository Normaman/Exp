import torch
import torch.nn.functional as F


@torch.no_grad()
def region_errors(prediction,target,degraded,task):
    dy,dx=torch.gradient(target.mean(1),dim=(-2,-1));energy=(dy.square()+dx.square()).sqrt()
    quantiles=torch.quantile(energy.flatten(1),torch.tensor([.25,.75],device=energy.device),dim=1)
    edge=energy>quantiles[1,:,None,None];flat=energy<=quantiles[0,:,None,None]
    error=(prediction-target).square().mean(1)
    gy,gx=torch.gradient(prediction-target,dim=(-2,-1))
    gradient_error=(gy.square()+gx.square()).mean(1)
    values={'flat_mse':(error,flat),'texture_mse':(error,edge),'texture_gradient_mse':(gradient_error,edge)}
    if task==3:
        residual=(degraded-target).abs().amax(1)
        near=F.avg_pool2d((residual<=2/255.)[:,None].float(),3,1,1)[:,0]>=1.
        values['near_clean_structure_mse']=(error,edge&near)
        values['rain_affected_mse']=(error,residual>4/255.)
    result={}
    for name,(value,mask) in values.items():
        count=mask.flatten(1).sum(1);valid=count>0
        if valid.any():result[name]=(((value*mask).flatten(1).sum(1)/count.clamp_min(1))[valid].sum().item(),int(valid.sum()))
    return result
