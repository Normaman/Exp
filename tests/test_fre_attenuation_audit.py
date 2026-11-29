import copy
import pytest
import torch
from torch import nn
from experiments.fre_attenuation_audit import attenuate, masks_for, diagnostics, fixed_roi, CONFIGS


class FakeFre(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.4))
    def forward(self, guide, feature):
        return feature*1.3+self.weight


def test_second_argument_used_and_identity_exact_and_hook_cleanup():
    model = nn.Module(); model.fre1 = FakeFre(); model.eval()
    # Intentionally incompatible guide shape: interpolation must use feature.
    guide, feature = torch.rand(1,3,32,32), torch.rand(1,12,8,8)
    state = copy.deepcopy(model.state_dict())
    with torch.inference_mode():
        native = model.fre1(guide,feature)
        for alpha in (0.,.5,.75,1.):
            with attenuate(model,'fre1',alpha):
                out = model.fre1(guide,feature)
            expected = native if alpha == 1 else feature+alpha*(native-feature)
            torch.testing.assert_close(out,expected,rtol=0,atol=0)
    with pytest.raises(RuntimeError,match='intentional'):
        with attenuate(model,'fre1',.5):
            raise RuntimeError('intentional')
    assert not model.fre1._forward_hooks
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v,state[k],rtol=0,atol=0)
    assert len(CONFIGS) == 7


def test_gt_input_masks_and_structure_damage_and_empty_regions():
    torch.manual_seed(4)
    target = torch.rand(1,3,32,32)*.8+.1
    image = target.clone()
    masks = masks_for(image,target,3)
    assert masks['near_clean_structure'].any()
    assert not masks['near_clean_structure'][:,0,:].any()
    perfect = diagnostics(target,image,target,masks)
    damaged = diagnostics(target*.8,image,target,masks)
    assert perfect['near_clean_structure_gradient_l1'] == 0
    assert damaged['near_clean_structure_gradient_l1'] > 0
    assert perfect['rain_affected_mse'] is None
    noise_masks = masks_for(image,target,1)
    assert 'near_clean_structure' not in noise_masks
    assert diagnostics(target,image,target,noise_masks)['near_clean_structure_mse'] is None


def test_roi_is_fixed_before_predictions_and_respects_bounds():
    mask = torch.zeros(1,40,50,dtype=torch.bool); mask[:,20:,30:] = True
    roi = fixed_roi(mask,16)
    assert roi == fixed_roi(mask,16)
    x0,y0,x1,y1 = roi
    assert 0 <= x0 < x1 <= 50 and 0 <= y0 < y1 <= 40
    assert fixed_roi(torch.ones(1,12,14,dtype=torch.bool),96) == (0,0,14,12)
