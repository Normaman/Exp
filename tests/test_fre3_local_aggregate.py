import pytest
import torch

from net.model_frequency_expert_ablation import AdaIR as Official
from net.model_original import FreRefine
from experiments.structure_matching.fre3_local_aggregate.model import (
    AdaIR,ARMS,AggregateFreRefine,ConditionalLocalAggregation,MARKERS)

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


@pytest.mark.parametrize('arm',ARMS)
def test_official_init_is_exact_and_checkpoint_is_arm_scoped(arm):
    original=Official(configuration='original',**TINY).eval()
    model=AdaIR(configuration='fre3_local_aggregate_'+arm,**TINY).eval()
    report=model.load_state_dict(original.state_dict(),strict=False)
    assert all(key.startswith(('fre3.frequency_refine.local.',
        'fre3.frequency_refine.local_aggregate.')) or key in MARKERS for key in report.missing_keys)
    x=torch.randn(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(x),original(x),rtol=0,atol=0)
    native=AdaIR(configuration='fre3_local_aggregate_'+arm,**TINY)
    native.load_state_dict(model.state_dict(),strict=True)
    other='conv' if arm!='conv' else 'aggregate'
    with pytest.raises(RuntimeError,match='different'):
        model.load_state_dict(AdaIR(configuration='fre3_local_aggregate_'+other,**TINY).state_dict())


def test_local_aggregation_starts_as_original_and_has_learning_gradients():
    torch.manual_seed(31)
    original=FreRefine(16).eval();replacement=AggregateFreRefine(16).eval()
    replacement.load_state_dict(original.state_dict(),strict=False)
    low=torch.randn(2,16,9,11);high=torch.randn_like(low)
    with torch.no_grad():torch.testing.assert_close(replacement(low,high),original(low,high),rtol=0,atol=0)
    replacement.train();local=replacement.local_aggregate
    opt=torch.optim.SGD(local.parameters(),lr=.01)
    for _ in range(2):
        opt.zero_grad(set_to_none=True);replacement(low,high).square().mean().backward();opt.step()
    for name in ('gate_delta.weight','gamma','aggregate_out.weight','q.weight','k.weight','v.weight'):
        grad=dict(local.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all(),name
    assert local.gamma.grad.abs()>0 and local.q.weight.grad.abs().sum()>0


def test_gate_correction_is_bounded_and_spatial():
    local=ConditionalLocalAggregation(8,width=4)
    low=torch.randn(1,8,7,9);high=torch.randn_like(low)
    gate=torch.sigmoid(torch.randn(1,8,1,1))
    local.gate_delta.weight.data.normal_();local.gate_delta.bias.data.normal_()
    cond=local.condition(torch.cat((low,high),1))
    delta=torch.tanh(local.gate_delta(cond));out=gate+gate*(1-gate)*delta
    assert out.shape==high.shape and out.min()>=0 and out.max()<=1
    assert out.std(dim=(-2,-1)).mean()>0
