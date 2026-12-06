import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.fre_reset_ablation.model import AdaIR as OldReset
from experiments.fre_scale_reset.model import AdaIR,ARMS,initialization_record,optimizer_groups
from experiments.fre_scale_reset.audit import raw_statistics,assert_safe_raw_statistics


def tiny_source():
    options = dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    torch.manual_seed(17)
    source = Source(**options)
    with torch.no_grad():
        for level in (1,2,3):
            fre = getattr(source,f"fre{level}")
            fre.para1.fill_(.25)
            fre.para2.fill_(.8)
            fre.frequency_refine.proj.weight.fill_(.17)
    return source,options


def test_preserve_only_source_skip_and_common_initial_outputs():
    source,options = tiny_source()
    with torch.no_grad():
        for level in (1,2,3):
            getattr(source,f"fre{level}").para2.fill_(.01*level)
    state = copy.deepcopy(source.state_dict())
    expected = None
    records = {}
    for arm in ARMS:
        net = AdaIR(**options,configuration="fre_scale_reset_"+arm,source_state=state,reset_seed=123).eval()
        optimizer_groups(net,5e-6,1e-5,5e-5)
        records[arm] = initialization_record(net)
        for level in (1,2,3):
            fre = getattr(net,f"fre{level}")
            assert torch.equal(fre.para2,state[f"fre{level}.para2"])
            assert fre.para1.count_nonzero() == 0
        torch.manual_seed(12)
        with torch.no_grad():
            output = net(torch.rand(1,3,32,40))
        if expected is None:
            expected = output
        else:
            assert torch.equal(expected,output)
    assert len({r["non_fre_sha256"] for r in records.values()}) == 1
    assert len({r["preserved_skip_sha256"] for r in records.values()}) == 1
    assert records["B"]["reset_fre_sha256"] == records["C"]["reset_fre_sha256"]
    assert all(r["source_fre_tensors_loaded"] == 3 and r["source_fre_internal_tensors_loaded"] == 0 for r in records.values())
    assert all(torch.equal(v,state[n]) for n,v in source.state_dict().items())


@pytest.mark.parametrize("arm",ARMS)
def test_groups_gradient_opening_and_strict_checkpoint(arm):
    source,options = tiny_source()
    net = AdaIR(**options,configuration="fre_scale_reset_"+arm,source_state=source.state_dict())
    groups = optimizer_groups(net,5e-6,1e-5,5e-5)
    assignments = {id(p):g["name"] for g in groups for p in g["params"]}
    assert all(assignments[id(getattr(net,f"fre{i}").para2)] == "retained_adapters" for i in (1,2,3))
    assert all(assignments[id(getattr(net,f"fre{i}").para1)] == "reset_fre" for i in (1,2,3))
    head = net.fre1.frequency_refine.proj.weight if arm == "A" else net.fre1.output.weight
    # Synthetic unit-only gradient check, NOT a real training experiment.
    optimizer = torch.optim.AdamW(groups)
    x,target = torch.rand(1,3,32,32),torch.rand(1,3,32,32)
    for step in range(2):
        optimizer.zero_grad()
        (net(x)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        if step == 0:
            assert head.grad.norm() == 0
            assert net.fre1.para1.grad.norm() > 0
        else:
            assert head.grad.norm() > 0
        optimizer.step()
    clone = AdaIR(**options,configuration="fre_scale_reset_"+arm)
    clone.load_state_dict(net.state_dict(),strict=True)
    with pytest.raises(RuntimeError):
        net.load_state_dict(OldReset(**options,configuration="fre_reset_"+arm).state_dict(),strict=True)


def test_raw_guard_rejects_catastrophe_but_not_ordinary_clipping():
    normal = raw_statistics(torch.tensor([-.01,.2,.8,1.01]))
    assert_safe_raw_statistics(normal)
    with pytest.raises(RuntimeError):
        assert_safe_raw_statistics(raw_statistics(torch.full((3,4,4),40.)))
    with pytest.raises(RuntimeError):
        raw_statistics(torch.tensor([float("inf")]))


def test_source_required_for_training_initialization_record():
    _,options = tiny_source()
    net = AdaIR(**options,configuration="fre_scale_reset_A")
    with pytest.raises(RuntimeError):
        initialization_record(net)


def test_full_sanity_audit_writes_safety_record_before_optimization(tmp_path):
    import lightning.pytorch as pl
    from experiments.fre_scale_reset.train import StudyExperiment
    from experiments.coherent_band_recovery.training import identity

    source,options = tiny_source()
    module = StudyExperiment.__new__(StudyExperiment)
    pl.LightningModule.__init__(module)
    module.cfg = dict(arm="C",seed=17,patch_size=32,train_root="unit-only",
        source_sha256="unit-only",lists_sha256={},code_sha256={},epochs=20,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,audit_crops_per_task=10)
    module.net = AdaIR(**options,configuration="fre_scale_reset_C",source_state=source.state_dict())
    object.__setattr__(module,"_reference",source.eval().requires_grad_(False))
    module.results = tmp_path/"C";module.checkpoints = tmp_path/"weights"
    module.results.mkdir()
    module.history_path = module.results/"history.json"
    module.history = []
    groups = optimizer_groups(module.net,5e-6,1e-5,5e-5)
    module.trainability = {g["name"]:dict(lr=g["lr"]) for g in groups}
    module.initialization = initialization_record(module.net)
    module._validation_handles = []
    module._trainer = SimpleNamespace(sanity_checking=True,current_epoch=0,global_step=0)
    module.log = lambda *args,**kwargs: None
    module.on_fit_start()
    module.on_validation_epoch_start()
    with torch.inference_mode():
        for index,task in enumerate((1,3,4,5,6)):
            image = torch.rand(1,3,32,32)
            metadata = [[f"synthetic-{task}"],torch.tensor([task]),[f"synthetic-content-{task}"]]
            module.validation_step((metadata,image,image*.9),index)
        module.on_validation_epoch_end()
    audit = json.loads((module.results/"initial_scale_audit.json").read_text())
    initial = json.loads((module.results/"initial_metrics.json").read_text())
    assert audit["status"] == "passed" and audit["images"] == 5
    assert audit["optimizer_updates"] == 0 and audit["recipe_sha256"] == identity(module.cfg)
    assert "raw_rms" in initial["mechanism"]
    assert "fre1_input_rms" in initial["mechanism"]
    assert not module._validation_handles
    module._trainer.sanity_checking = False
    module._trainer.datamodule = SimpleNamespace(start_epoch=0,sampler=SimpleNamespace(last_iterator_epoch=0))
    module.on_train_start()
    (module.results/"initial_scale_audit.json").unlink()
    with pytest.raises(RuntimeError,match="Missing full"):
        module.on_train_start()
