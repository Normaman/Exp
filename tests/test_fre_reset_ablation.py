import copy
import json

import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.fre_reset_ablation.model import AdaIR, ARMS, initialization_record, optimizer_groups
from experiments.fre_reset_ablation.run import directories, job_status, common_identity
from experiments.afr_fre.resume_safe import SnapshotSampler


def tiny_source():
    options = dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    torch.manual_seed(17)
    source = Source(**options)
    # A genuinely nontrivial pretrained-like Fre state that MUST be discarded.
    with torch.no_grad():
        for level in (1,2,3):
            fre = getattr(source,f"fre{level}")
            fre.para1.fill_(.25)
            fre.para2.fill_(.8)
            fre.frequency_refine.proj.weight.fill_(.17)
    return source,options


def test_same_surroundings_fresh_modules_and_equal_initial_outputs():
    source,options = tiny_source()
    state = copy.deepcopy(source.state_dict())
    nets = {arm:AdaIR(**options,configuration="fre_reset_"+arm,source_state=state,reset_seed=123).eval() for arm in ARMS}
    records = {arm:initialization_record(net) for arm,net in nets.items()}
    assert len({r["non_fre_sha256"] for r in records.values()}) == 1
    assert records["B"]["reset_fre_sha256"] == records["C"]["reset_fre_sha256"]
    assert records["A"]["reset_fre_sha256"] != records["B"]["reset_fre_sha256"]
    assert all(torch.equal(v,state[n]) for n,v in source.state_dict().items())
    for net in nets.values():
        for level in (1,2,3):
            fre = getattr(net,f"fre{level}")
            assert torch.equal(fre.para1,torch.zeros_like(fre.para1))
            assert torch.equal(fre.para2,torch.ones_like(fre.para2))
    for shape in ((1,3,32,32),(1,3,32,40)):
        x = torch.rand(*shape)
        with torch.no_grad():
            outputs = [net(x) for net in nets.values()]
        assert all(torch.equal(outputs[0],v) for v in outputs)
    # Init is reproducible despite intervening RNG use or construction order.
    torch.randn(77)
    other = AdaIR(**options,configuration="fre_reset_C",source_state=state,reset_seed=123)
    assert initialization_record(other)["reset_fre_sha256"] == records["C"]["reset_fre_sha256"]


@pytest.mark.parametrize("arm",ARMS)
def test_optimizer_coverage_standard_zero_scale_opens_and_native_reload(arm):
    source,options = tiny_source()
    net = AdaIR(**options,configuration="fre_reset_"+arm,source_state=source.state_dict())
    groups = optimizer_groups(net,5e-6,1e-5,5e-5)
    named = dict(net.named_parameters())
    fresh_ids = {id(p) for g in groups if g["name"] == "reset_fre" for p in g["params"]}
    assert fresh_ids == {id(p) for n,p in named.items() if p.requires_grad and n.startswith(("fre1.","fre2.","fre3."))}
    if arm == "A":
        assert not net.fre1.conv.weight.requires_grad
        assert net.fre1.band_cutoff[-1].weight.requires_grad
        head = net.fre1.frequency_refine.proj.weight
    else:
        assert net.fre1.core.predict.readout.weight.requires_grad == (arm == "C")
        head = net.fre1.output.weight
    # Synthetic unit test only, not a real experiment or a training launch.
    opt = torch.optim.AdamW(groups)
    x,target = torch.rand(1,3,32,32),torch.rand(1,3,32,32)
    for step in range(2):
        opt.zero_grad()
        (net(x)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        if step == 0:
            assert head.grad.norm() == 0
            assert net.fre1.para1.grad.norm() > 0
        else:
            assert head.grad.norm() > 0
            if arm == "C":
                assert net.fre1.core.predict.readout.weight.grad.norm() > 0
        opt.step()
    clone = AdaIR(**options,configuration="fre_reset_"+arm)
    clone.load_state_dict(net.state_dict(),strict=True)
    net.eval();clone.eval()
    with torch.no_grad():
        assert torch.equal(net(x),clone(x))
    wrong = AdaIR(**options,configuration="fre_reset_"+("B" if arm == "A" else "A"))
    with pytest.raises(RuntimeError):
        wrong.load_state_dict(net.state_dict(),strict=True)


def test_resume_plan_skips_completed_and_starts_untouched(tmp_path,monkeypatch):
    import experiments.fre_reset_ablation.run as runner
    monkeypatch.setattr(runner,"ROOT",tmp_path)
    cfg = dict(tag="test",arm="A")
    assert job_status(cfg,False) == "fresh"
    results,weights = directories(cfg)
    results.mkdir(parents=True)
    (results/"configuration.json").write_text(json.dumps(cfg))
    weights.mkdir(parents=True)
    (weights/"last.ckpt").write_bytes(b"placeholder")
    with pytest.raises(RuntimeError):
        job_status(cfg,False)
    assert job_status(cfg,True) == "resume"
    (results/"complete.json").write_text(json.dumps(dict(recipe_sha256=common_identity(cfg))))
    assert job_status(cfg,True) == "complete"
    assert job_status(dict(cfg,arm="B"),True) == "fresh"
    with pytest.raises(RuntimeError):
        job_status(dict(cfg,epochs=100),True)
    with pytest.raises(RuntimeError):
        job_status(dict(cfg,arm="B",epochs=100),True)


def test_shared_sampling_and_resume_epoch_are_arm_independent():
    samples = [dict(de_type=task) for task in (1,1,3,4,5,6)]
    a,b = [SnapshotSampler(samples,24,20261013) for _ in range(2)]
    a.set_epoch(5);b.set_epoch(5)
    iterator = iter(a)
    first = next(iterator)
    a.set_epoch(6)
    # A prefetched iterator keeps its immutable draw seeds even after set_epoch.
    assert [first,*iterator] == list(b)
    assert list(a) != list(b)
