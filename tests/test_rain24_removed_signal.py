import numpy as np
import torch

from experiments.fre_attenuation_audit import masks_for
from experiments.grid_stage_localization import direction_descriptor
from experiments.rain24_removed_signal import residuals, direction_gains, shared_limit


def test_signed_residuals_keep_negative_correction_and_identity():
    x=torch.tensor([[[[.4,.5]]]]).expand(1,3,1,2)
    y=torch.tensor([[[[.5,.3]]]]).expand_as(x)
    prediction=torch.tensor([[[[.7,.2]]]]).expand_as(x)
    actual,true,excess=residuals(x,y,prediction)
    assert actual.min()<0 and actual.max()>0
    torch.testing.assert_close(excess,y-prediction,atol=1e-7,rtol=0)
    _,_,perfect=residuals(x,y,y)
    assert torch.count_nonzero(perfect)==0


def test_direction_descriptor_detects_selective_structure_suppression():
    yy=torch.arange(48).float()[:,None];xx=torch.arange(48).float()[None,:]
    a=.1*torch.sin(xx*.7).expand(48,48)
    b=.1*torch.sin(yy*1.1).expand(48,48)
    target=(.5+a+b)[None,None].expand(1,3,-1,-1).clone()
    image=target.clone()
    masks=masks_for(image,target,3)
    descriptor=direction_descriptor(target,masks,(2,2,46,46))
    predicted=(.5+.4*a+b)[None,None].expand_as(target)
    gains=direction_gains(predicted,descriptor)
    removed,true,excess=residuals(image,target,predicted)
    assert torch.count_nonzero(true)==0
    torch.testing.assert_close(direction_gains(excess,descriptor),1-gains,atol=1e-6,rtol=0)
    assert abs(float(gains.min())-.4)<.08
    assert abs(float(gains.max())-1)<.08


def test_shared_plot_scale_includes_all_conditions():
    small=torch.full((1,3,8,8),-.02)
    large=torch.full_like(small,.2)
    assert np.isclose(shared_limit([small,large],(0,0,8,8)),.2)
