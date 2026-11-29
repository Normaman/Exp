from types import SimpleNamespace
import copy

import torch

from experiments.reference_selection_audit import (candidate_report,override_local,capture_local,
    gradient_vectors,group_name,audit_gradients)
from experiments.structure_matching.operators import LocalCorrection

torch.set_num_threads(2)


def test_broader_candidates_contain_local_and_never_include_self():
    torch.manual_seed(7)
    q,k=torch.randn(1,16,8,12),torch.randn(1,16,8,12)
    result=candidate_report(q,k,torch.rand(1,3,16,24),queries=32,seed=7)
    assert result['broad_candidates']>=result['local_candidates']
    assert result['broad_oracle_structure']<=result['local_oracle_structure']+1e-7
    constant=candidate_report(q,k,torch.zeros(1,3,16,24),queries=8,seed=7)
    assert constant['local_oracle_structure']==0


def test_interventions_are_reversible_and_do_not_change_parameters():
    layer=LocalCorrection(16,'match').eval()
    layer.gamma.data.fill_(.1)
    initial=copy.deepcopy(layer.state_dict())
    inputs=[torch.randn(1,16,6,8) for _ in range(3)]
    with capture_local(layer) as captured:native=layer(*inputs)
    with override_local(layer,'bypass'):
        torch.testing.assert_close(layer(*inputs),inputs[2])
    with override_local(layer,'uniform'):
        assert torch.isfinite(layer(*inputs)).all()
    torch.testing.assert_close(layer(*inputs),native,atol=0,rtol=0)
    assert set(captured)=={'low','high','gated','output'}
    for name,value in layer.state_dict().items():torch.testing.assert_close(value,initial[name],atol=0,rtol=0)
    assert 'forward' not in layer.__dict__


def test_raw_gradient_vectors_do_not_accumulate_and_keep_unused_parameters():
    a=torch.nn.Parameter(torch.tensor([1.,2.]));b=torch.nn.Parameter(torch.tensor([3.]))
    parameters=[('latent.test',a),('fre3.unused',b)]
    gradients=gradient_vectors(a.square().sum(),parameters)
    torch.testing.assert_close(gradients['latent'],torch.tensor([2.,4.]))
    assert gradients['fre3_shared'].item()==0
    assert a.grad is None and b.grad is None
    assert group_name('fre3.frequency_refine.local.q.weight')=='local_correction'
    assert group_name('encoder_level1.0.attn.qkv.weight') is None
