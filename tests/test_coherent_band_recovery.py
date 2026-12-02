import copy

import pytest
import torch
from torch import nn

from experiments.coherent_band_recovery.model import AdaIR
from experiments.coherent_band_recovery.operators import (
    AUDITS, BASES, BandSpatialRecovery, NoMessageCorrection, analysis, synthesis,
)
from experiments.local_band_transfer_v2.diagnose import intervention
from experiments.local_band_transfer_v2.model import AdaIR as V2
from experiments.local_band_transfer_v2.operators import LocalCrossBandRefine


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(2)
    torch.manual_seed(17)


def tiny_source():
    net=V2(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4],
           configuration="fre_replace_v2_proposal").eval()
    # Simulate a NONZERO fitted base correction, not the zero-initialized toy.
    with torch.no_grad():
        for level in (1,2,3):
            fre=getattr(net,f"fre{level}")
            fre.para1.fill_(.3)
            nn.init.normal_(fre.frequency_refine.band_update[-1].weight,std=.02)
            nn.init.normal_(fre.frequency_refine.band_update[-1].bias,std=.01)
    return net


@pytest.mark.parametrize("basis",BASES)
@pytest.mark.parametrize("size",[(8,10),(7,9),(1,1)])
def test_transforms_are_invertible_and_differentiable(basis,size):
    x=torch.randn(2,4,*size,requires_grad=True)
    bands,original=analysis(x,basis)
    restored=synthesis(bands,original,basis)
    torch.testing.assert_close(restored,x,rtol=1e-6,atol=1e-6)
    restored.sum().backward()
    torch.testing.assert_close(x.grad,torch.ones_like(x))


@torch.no_grad()
def test_base_matches_old_zero_message_function_and_physically_removes_routes():
    old=LocalCrossBandRefine(8).eval()
    nn.init.normal_(old.band_update[-1].weight,std=.1)
    new=NoMessageCorrection(old).eval()
    x,low,high,image=(torch.rand(2,c,12,14) for c in (8,8,8,3))
    hook=old.band_update.register_forward_pre_hook(lambda m,inputs:(torch.cat((
        inputs[0][:,:8],torch.zeros_like(inputs[0][:,8:16]),inputs[0][:,16:]),1),))
    try:
        expected=old.forward_with_context(low,high,image=image,restoration=x)
    finally:
        hook.remove()
    actual,_=new(low,high,x)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
    assert new.band_update[0].in_channels==16
    assert not any(s in n for n,_ in new.named_parameters()
                   for s in ("prompt_encoder","compatibility","value_proj"))


@pytest.mark.parametrize("basis",BASES)
def test_neutral_start_is_not_a_dead_routing_head(basis):
    op=BandSpatialRecovery(8,basis=basis,row_chunk=3)
    x=torch.randn(1,8,13,17,requires_grad=True)
    guide=torch.randn_like(x)
    innovation=op(x,guide)
    assert torch.count_nonzero(innovation)==0
    # Nonzero values + direct differential writeback permit an immediate
    # gradient to the zero score READOUT. Encoder gets gradients after it moves.
    loss=(innovation*torch.randn_like(innovation)).mean()
    loss.backward()
    assert torch.isfinite(op.score[-1].weight.grad).all()
    assert float(op.score[-1].weight.grad.abs().sum())>0


@pytest.mark.parametrize("basis",BASES)
def test_interventions_control_actual_aggregation_not_an_auxiliary_feature(basis):
    op=BandSpatialRecovery(8,basis=basis,row_chunk=2)
    # Synthetic nonzero readout checks wiring, NOT trained usefulness.
    nn.init.normal_(op.score[-1].weight,std=.2)
    x,guide=torch.randn(1,8,11,13),torch.randn(1,8,11,13)
    native=op(x,guide)
    assert float(native.detach().square().mean())>0
    for mode in ("no_condition","shuffle_condition","shuffle_weights"):
        op.audit=mode
        changed=op(x,guide)
        assert not torch.allclose(changed,native,rtol=1e-5,atol=1e-7)
    op.audit="fixed_weights"
    assert torch.count_nonzero(op(x,guide))==0


@pytest.mark.parametrize("basis",BASES)
def test_constant_fields_do_not_acquire_new_spatial_correction(basis):
    op=BandSpatialRecovery(8,basis=basis)
    nn.init.normal_(op.score[-1].weight,std=.3)
    x=torch.randn(1,8,1,1).expand(1,8,10,12)
    guide=torch.randn(1,8,10,12)
    for mode in AUDITS:
        op.audit=mode
        torch.testing.assert_close(op(x,guide),torch.zeros_like(x),rtol=0,atol=2e-6)


def test_row_chunks_match_forward_and_backward():
    a=BandSpatialRecovery(8,row_chunk=2)
    nn.init.normal_(a.score[-1].weight,std=.2)
    b=copy.deepcopy(a); b.row_chunk=100
    x=torch.randn(1,8,13,15); guide=torch.randn_like(x)
    ya,yb=a(x,guide),b(x,guide)
    torch.testing.assert_close(ya,yb,rtol=1e-5,atol=1e-6)
    ya.square().mean().backward();yb.square().mean().backward()
    for pa,pb in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(pa.grad,pb.grad,rtol=2e-4,atol=1e-7)


@pytest.mark.parametrize("basis",BASES)
@pytest.mark.parametrize("writeback",["direct","through_tail"])
def test_three_scale_migration_matches_source_zero_messages(basis,writeback):
    source=tiny_source()
    original=copy.deepcopy(source.state_dict())
    net=AdaIR(source,basis=basis,writeback=writeback).eval()
    image=torch.rand(1,3,32,32)
    with torch.no_grad():
        with intervention(source,"zero_messages"):
            expected=source(image)
        actual=net(image)
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=2e-6)
    for k,v in source.state_dict().items():
        torch.testing.assert_close(v,original[k],rtol=0,atol=0)
    assert all(getattr(net.backbone,f"fre{i}").spatial.basis==basis for i in (1,2,3))
    assert not any("prompt_encoder" in n or "compatibility" in n for n,_ in net.named_parameters())


def test_direct_writeback_gradient_is_not_multiplied_by_legacy_para1():
    source=tiny_source()
    with torch.no_grad():
        for level in (1,2,3):getattr(source,f"fre{level}").para1.zero_()
    net=AdaIR(source,writeback="direct")
    x,target=torch.rand(1,3,32,32),torch.rand(1,3,32,32)
    (net(x)-target).abs().mean().backward()
    gradients=[getattr(net.backbone,f"fre{i}").spatial.score[-1].weight.grad for i in (1,2,3)]
    assert all(g is not None and torch.isfinite(g).all() and float(g.abs().sum())>0 for g in gradients)


def test_same_capacity_controls_and_cross_arm_checkpoint_guard():
    source=tiny_source()
    a=AdaIR(source,basis="haar");b=AdaIR(source,basis="polyphase")
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())
    assert list(dict(a.named_parameters()))==list(dict(b.named_parameters()))
    with pytest.raises(RuntimeError,match="basis/writeback"):
        b.load_state_dict(a.state_dict())
    a.load_state_dict(a.state_dict())


def test_cpu_bfloat16_backward_is_finite():
    op=BandSpatialRecovery(8,row_chunk=2)
    x,guide=torch.randn(1,8,12,14),torch.randn(1,8,12,14)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        delta=op(x,guide)
        loss=(delta+torch.randn_like(delta)).square().mean()
    loss.backward()
    assert torch.isfinite(delta).all()
    assert torch.isfinite(op.score[-1].weight.grad).all()


def test_full_backbone_cpu_bfloat16_backward_is_finite():
    net=AdaIR(tiny_source())
    image,target=torch.rand(1,3,32,32),torch.rand(1,3,32,32)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        output=net(image)
        loss=(output.float()-target).abs().mean()
    loss.backward()
    assert torch.isfinite(output).all()
    for level in (1,2,3):
        grad=getattr(net.backbone,f"fre{level}").spatial.score[-1].weight.grad
        assert grad is not None and torch.isfinite(grad).all()
