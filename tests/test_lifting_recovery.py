import copy
from pathlib import Path
import torch
import pytest

from experiments.lifting_recovery.operators import ARMS,LiftingCore,RecoveryFre
from experiments.lifting_recovery.model import AdaIR,optimizer_groups
from experiments.bottleneck_afem.model import AdaIR as Source


def test_learned_transform_round_trip_and_identity_recovery():
    torch.manual_seed(3)
    core=LiftingCore(8,"conditioned")
    for layer in (core.predict.readout,core.update.readout):
        torch.nn.init.normal_(layer.weight,std=.03)
        torch.nn.init.normal_(layer.bias,std=.03)
    a,d,c=torch.randn(2,8,5,7),torch.randn(2,24,5,7),torch.randn(2,24,5,7)
    aa,dd=core.synthesize(*core.analyze(a,d,c),c)
    assert torch.allclose(aa,a,atol=1e-6,rtol=1e-6)
    assert torch.allclose(dd,d,atol=1e-6,rtol=1e-6)
    for shape in ((2,8,10,14),(1,8,9,11)):
        image=torch.randn(*shape)
        condition=torch.randn(shape[0],24,(shape[2]+1)//2,(shape[3]+1)//2)
        core.audit="identity_restorer"
        assert torch.allclose(core(image,condition),image,atol=1e-6,rtol=1e-6)


def test_head_gradients_and_useful_intervention_wiring():
    torch.manual_seed(7)
    core=LiftingCore(8,"lifting")
    x=torch.randn(2,8,10,14,requires_grad=True)
    native=core(x)
    native.square().mean().backward()
    for module in (core.predict,core.update):
        assert module.readout.weight.grad is not None
        assert module.readout.weight.grad.norm()>0
    for module in core.restore:
        assert module.readout.weight.grad.norm()>0
    # Initially the lifting transform is intentionally identical to fixed Haar.
    core.audit="fixed_transform"
    assert torch.equal(core(x),native)
    for layer in (core.predict.readout,core.update.readout):
        torch.nn.init.normal_(layer.weight,std=.05)
    core.audit="native"
    learned=core(x)
    core.audit="fixed_transform"
    assert (learned-core(x)).abs().max()>1e-6


def tiny_source():
    opts=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source=Source(**opts)
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f"fre{i}").para1.fill_(.3)
            getattr(source,f"fre{i}").para2.fill_(.8)
    return source,opts


def test_common_start_all_four_arms_and_complete_replacement():
    source,opts=tiny_source()
    base=AdaIR(**opts,configuration="lifting_recovery_fixed",source_state=source.state_dict())
    # Simulate a nontrivially fitted common restorer. P/U remain zero, so
    # equivalence cannot rely on an untrained/identity recovery operator.
    with torch.no_grad():
        for i in (1,2,3):
            for band in getattr(base,f"fre{i}").core.restore:
                band.readout.weight.normal_(std=.12)
    state=copy.deepcopy(base.state_dict())
    image=torch.rand(1,3,32,32)
    expected=base.eval()(image)
    for arm in ARMS:
        net=AdaIR(**opts,configuration="lifting_recovery_"+arm)
        net.load_common(state)
        assert torch.equal(net.eval()(image),expected),arm
        assert not any(part in name for name in net.state_dict() for part in
                       ("channel_cross_","frequency_refine","score_gen","rate_conv"))
        groups=optimizer_groups(net,5e-6,1e-5,5e-5)
        assert sum(len(g["params"]) for g in groups)==sum(p.requires_grad for p in net.parameters())
        net.train()
        (net(image)-image*.8).square().mean().backward()
        missing=[n for n,p in net.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing,missing
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        clone=AdaIR(**opts,configuration="lifting_recovery_"+arm)
        clone.load_state_dict(net.state_dict(),strict=True)
    wrong=dict(state);wrong["fre1.core.predict.readout.bias"]=torch.ones_like(wrong["fre1.core.predict.readout.bias"])
    with pytest.raises(RuntimeError):base.load_common(wrong)


def test_capacity_matches_transform_parameters_and_fitting_scope():
    source,opts=tiny_source()
    counts={}
    for arm in ("fixed","capacity","lifting","conditioned"):
        net=AdaIR(**opts,configuration="lifting_recovery_"+arm,source_state=source.state_dict())
        optimizer_groups(net,5e-6,1e-5,5e-5)
        counts[arm]=sum(p.numel() for p in net.parameters() if p.requires_grad)
        if arm=="fixed":
            optimizer_groups(net,5e-6,1e-5,2e-4,fitting=True)
            assert all(n.startswith(("fre1.core.restore.","fre2.core.restore.","fre3.core.restore.",
                "fre1.output.","fre2.output.","fre3.output.")) for n,p in net.named_parameters() if p.requires_grad)
    assert counts["capacity"]==counts["lifting"]
    assert counts["fixed"]<counts["lifting"]<counts["conditioned"]


def test_bf16_core_roundtrip_and_parameter_gradients():
    torch.manual_seed(13)
    core=LiftingCore(8,"conditioned")
    torch.nn.init.normal_(core.predict.readout.weight,std=.03)
    torch.nn.init.normal_(core.update.readout.weight,std=.03)
    x=torch.randn(2,8,10,14,requires_grad=True)
    c=torch.randn(2,24,5,7,requires_grad=True)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        output=core(x,c)
        loss=output.float().square().mean()
    loss.backward()
    assert torch.isfinite(output).all() and torch.isfinite(c.grad).all()
    assert c.grad.norm()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
