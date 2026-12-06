import copy
import json
import time
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.fmr_fre_v2.operators import ARMS,AUDITS,SplitReconstruction,RecoveryFre
from experiments.fmr_fre_v2.model import AdaIR,initialization_record,optimizer_groups
from experiments.fmr_fre_v2.losses import reconstruction_terms,GradientBudget

WEIGHTS = dict(background=.01,residual=.01,closure=.005)


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("arm",ARMS)
@pytest.mark.parametrize("shape",[(1,8,10,14),(2,8,9,11),(1,8,1,1)])
def test_shapes_zero_write_and_independent_initial_outputs(arm,shape):
    core = SplitReconstruction(8,arm)
    image,x = torch.randn(shape[0],3,13,17),torch.randn(shape)
    payload,aux = core(image,x,return_aux=True)
    assert payload.shape == shape and payload.count_nonzero() == 0
    assert torch.equal(payload,core(image,x))
    assert torch.equal(aux["background"],aux["observation"])
    assert aux["residual"].count_nonzero() == 0
    assert core.background_rgb.weight.count_nonzero() > 0
    assert core.residual_rgb.weight.count_nonzero() > 0


def opened(arm="mutual"):
    torch.manual_seed(7)
    core = SplitReconstruction(8,arm)
    with torch.no_grad():
        core.background_readout.weight.normal_(std=.05)
        core.residual_readout.weight.normal_(std=.05)
    return core


@pytest.mark.parametrize("arm",ARMS)
def test_auxiliary_paths_open_on_first_update_and_all_gradients(arm):
    torch.manual_seed(21)
    core = SplitReconstruction(8,arm)
    image,x = torch.randn(2,3,13,17),torch.randn(2,8,9,11)
    target = image*.8
    optim = torch.optim.AdamW(core.parameters(),lr=1e-3)
    for step in range(2):
        optim.zero_grad()
        payload,aux = core(image,x,return_aux=True)
        prediction = F.interpolate(aux["background"],size=image.shape[-2:],mode="bilinear",align_corners=False)
        terms = reconstruction_terms(prediction,target,{"fre":aux},WEIGHTS)
        loss = terms["main"]+terms["auxiliary"]+(payload-.2).square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
        assert core.background_readout.weight.grad.norm() > 0
        assert core.residual_readout.weight.grad.norm() > 0
        if step:
            assert core.stem[0].weight.grad.norm() > 0
            assert core.background_rgb.weight.grad.norm() > 0
            assert core.residual_rgb.weight.grad.norm() > 0
            for block in core.revisions:
                assert block.r_to_b.q.weight.grad.norm() > 0
                assert block.b_to_r.v.weight.grad.norm() > 0
                assert block.feedback[0].weight.grad.norm() > 0
        optim.step()


def test_separate_residual_readout_never_directly_changes_background():
    core = opened()
    image,x = torch.randn(1,3,13,17),torch.randn(1,8,9,11)
    before,aux1 = core(image,x,return_aux=True)
    with torch.no_grad():
        core.residual_readout.weight.mul_(3)
        core.residual_rgb.weight.mul_(-2)
    after,aux2 = core(image,x,return_aux=True)
    assert torch.equal(before,after) and torch.equal(aux1["background"],aux2["background"])
    assert (aux1["residual"]-aux2["residual"]).abs().max() > 1e-5
    a0,a,r,b = [torch.randn(1,16,5,7) for _ in range(4)]
    assert torch.equal(core.reconstruct(a0,a,r,b,(10,14))[0],core.reconstruct(a0,a,r*8,b,(10,14))[0])


def test_auxiliary_readouts_not_executed_during_normal_inference():
    core = opened()
    def forbidden(module,inputs):
        raise AssertionError("Training-only readout executed")
    handles = [layer.register_forward_pre_hook(forbidden) for layer in
               (core.residual_readout,core.background_rgb,core.residual_rgb)]
    try:
        assert torch.isfinite(core(torch.randn(1,3,13,17),torch.randn(1,8,9,11))).all()
    finally:
        for handle in handles:
            handle.remove()


def test_interventions_and_same_capacity_self_control():
    core = opened()
    image,x = torch.randn(2,3,13,17),torch.randn(2,8,9,11)
    native = core(image,x)
    values = {}
    for mode in AUDITS[1:]:
        core.audit = mode
        values[mode] = core(image,x)
        assert torch.isfinite(values[mode]).all()
        assert (values[mode]-native).abs().max() > 1e-6,mode
    assert values["off"].count_nonzero() == 0
    control = SplitReconstruction(8,"self")
    control.load_state_dict(core.state_dict(),strict=True)
    assert torch.equal(control(image,x),values["self_attention"])
    assert sum(p.numel() for p in control.parameters()) == sum(p.numel() for p in core.parameters())
    core.audit = "no_prior"
    assert torch.equal(core(image,x),core(image*3,x))


def test_signed_residual_targets_independence_and_nontrivial_closure():
    target = torch.ones(1,3,8,8)
    observed = torch.zeros_like(target)
    # Negative target residual is VALID for low-light restoration.
    stage = dict(background=target.clone(),residual=-target.clone(),observation=observed)
    terms = reconstruction_terms(target,target,{"fre":stage},WEIGHTS)
    assert all(v == 0 for v in terms.values())
    stage["residual"] = stage["residual"]+.3
    changed = reconstruction_terms(target,target,{"fre":stage},WEIGHTS)
    assert changed["main"] == 0 and changed["residual"] > .29 and changed["closure"] > .29
    stage["residual"] = -target.clone()
    stage["background"] = target+.2
    changed = reconstruction_terms(target,target,{"fre":stage},WEIGHTS)
    assert changed["residual"] == 0 and changed["closure"] > .19


def test_gradient_budget_cap_nonaccumulating_probes_and_resume():
    p = torch.nn.Parameter(torch.tensor([1.,2.]))
    main,aux = p.square().sum(),100*(p-4).square().sum()
    budget = GradientBudget(.2,25)
    row = budget.calibrate(main,aux,[p],0)
    assert row["scaled_probe_ratio"] <= .200001 and row["scale"] < 1
    assert row["cosine"] < 0 and p.grad is None
    assert budget.calibrate(main,aux,[p],0) is None
    assert budget.calibrate(main,aux,[p],1) is None
    clone = GradientBudget(.2,25)
    clone.load(budget.state())
    assert clone.state() == budget.state()
    (main+budget.scale*aux).backward()
    assert torch.isfinite(p.grad).all()
    with pytest.raises(RuntimeError):
        clone.load(dict(budget.state(),scale=float("nan")))


@pytest.mark.parametrize("arm",ARMS)
def test_bf16_loss_and_gradient_probe(arm):
    core = opened(arm)
    x = torch.randn(2,8,9,11,requires_grad=True)
    image = torch.randn(2,3,13,17)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        payload,aux = core(image,x,return_aux=True)
        pred = F.interpolate(aux["background"],size=image.shape[-2:],mode="bilinear",align_corners=False)
        terms = reconstruction_terms(pred,image*.8,{"fre":aux},WEIGHTS)
        main = terms["main"]+payload.float().square().mean()
        budget = GradientBudget(.2,25)
        budget.calibrate(main,terms["auxiliary"],[core.background_readout.weight,core.residual_readout.weight],0)
        loss = main+budget.scale*terms["auxiliary"]
    loss.backward()
    assert torch.isfinite(payload).all() and x.grad.norm() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())


def tiny_source():
    opts = dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source = Source(**opts)
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f"fre{i}").para1.fill_(.2)
            getattr(source,f"fre{i}").para2.fill_(.01*i)
    return source,opts


def test_full_model_source_preservation_pair_initial_parity_and_native_reload():
    source,opts = tiny_source()
    state = copy.deepcopy(source.state_dict())
    nets = {}
    for arm in ARMS:
        torch.manual_seed(18)
        nets[arm] = AdaIR(**opts,configuration="fmr_fre_v2_"+arm,source_state=state)
    common = {k:v for k,v in nets["mutual"].state_dict().items() if not k.startswith("_fmr_fre_v2_")}
    assert all(torch.equal(net.state_dict()[k],v) for net in nets.values() for k,v in common.items())
    for name,value in state.items():
        if not name.startswith(("fre1.","fre2.","fre3.")):
            assert torch.equal(nets["mutual"].state_dict()[name],value)
    x,target = torch.rand(1,3,32,32),torch.rand(1,3,32,32)
    for i in (1,2,3):
        with torch.no_grad():
            getattr(source,f"fre{i}").para1.zero_()
    with torch.no_grad():
        expected = source.eval()(x)
        assert all(torch.equal(net.eval()(x),expected) for net in nets.values())
    for arm,net in nets.items():
        groups = optimizer_groups(net,5e-6,1e-5,5e-5)
        assert all(p.requires_grad for p in net.parameters())
        record = initialization_record(net)
        assert record["version"] == 2 and record["source_fre_internal_tensors_loaded"] == 0
        assert not record["direct_r_to_background_concat"]
        optim = torch.optim.AdamW(groups)
        optim.zero_grad()
        pred,aux = net(x,return_aux=True)
        terms = reconstruction_terms(pred,target,aux,WEIGHTS)
        budget = GradientBudget()
        row = budget.calibrate(terms["main"],terms["auxiliary"],net.gradient_probe_parameters(),0)
        assert row["scaled_probe_ratio"] <= .200001
        (terms["main"]+budget.scale*terms["auxiliary"]).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        optim.step()
        clone = AdaIR(**opts,configuration="fmr_fre_v2_"+arm)
        clone.load_state_dict(net.state_dict(),strict=True)
        with torch.no_grad():
            assert torch.equal(net.eval()(x),clone.eval()(x))
            pred,aux = net(x,return_aux=True)
            assert torch.equal(pred,net(x))
    with pytest.raises(RuntimeError):
        nets["self"].load_state_dict(nets["mutual"].state_dict(),strict=True)


def test_structure_metrics_identical_under_autocast():
    from experiments.fmr_fre_v2.structure_metrics import derivatives,fixed_regions,region_metrics
    torch.manual_seed(17)
    target = torch.rand(1,3,64,64)
    image,pred = target+torch.randn_like(target)*.03,target+torch.randn_like(target)*.003
    masks,grad = fixed_regions(image,target)
    expected = region_metrics(pred,target,masks,grad)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        other_masks,other_grad = fixed_regions(image,target)
        native = region_metrics(pred,target,other_masks,other_grad)
        with torch.autocast("cpu",enabled=False):
            intervention = region_metrics(pred,target,other_masks,other_grad)
    assert native == intervention == expected
    assert torch.equal(grad,other_grad) and all(torch.equal(masks[k],other_masks[k]) for k in masks)
    assert derivatives(image).dtype == torch.float32


def test_lightning_reporting_loss_budget_and_checkpoint_contract(tmp_path):
    import lightning.pytorch as pl
    from experiments.fmr_fre_v2.train import StudyExperiment
    from experiments.coherent_band_recovery.training import identity
    source,opts = tiny_source()
    module = StudyExperiment.__new__(StudyExperiment)
    pl.LightningModule.__init__(module)
    module.cfg = dict(arm="mutual",seed=17,patch_size=32,train_root="synthetic-only",source_sha256="unit",
        lists_sha256={},code_sha256={},epochs=30,backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,
        audit_crops_per_task=1,aux_weights=WEIGHTS,aux_gradient_ratio=.2,gradient_probe_interval=25)
    module.net = AdaIR(**opts,source_state=source.state_dict())
    object.__setattr__(module,"_reference",source.eval().requires_grad_(False))
    module.results = tmp_path/"results"
    module.results.mkdir()
    module.checkpoints = tmp_path/"weights"
    module.history_path = module.results/"history.json"
    module.history,module.trainability,module._validation_handles,module._aux_probe_records = [],{},[],[]
    module._gradient_epoch = None
    module.epoch_started = time.monotonic()
    module.aux_budget = GradientBudget()
    optimizer_groups(module.net,5e-6,1e-5,5e-5)
    module.initialization = initialization_record(module.net)
    module._trainer = SimpleNamespace(sanity_checking=True,current_epoch=0,global_step=0)
    module.log = lambda *a,**kw: None
    module.on_fit_start()
    module.on_validation_epoch_start()
    with torch.inference_mode():
        for i,task in enumerate((1,3,4,5,6)):
            image = torch.rand(1,3,32,32)
            module.validation_step(([[str(task)],torch.tensor([task]),[str(task)]],image,image*.9),i)
        module.on_validation_epoch_end()
    report = json.loads((module.results/"initial_scale_audit.json").read_text())
    assert report["status"] == "passed" and report["optimizer_updates"] == 0
    assert report["recipe_sha256"] == identity(module.cfg) and not module._validation_handles
    image = image.clone()
    loss = module.training_step((None,image,image*.9),0)
    loss.backward()
    module.on_after_backward()
    module.on_train_epoch_end()
    assert (module.results/"aux_gradient_history.json").is_file()
    saved = {}
    module.on_save_checkpoint(saved)
    module.on_load_checkpoint(saved)
    assert saved["fmr_v2_aux_budget"] == module.aux_budget.state()
    saved["fmr_v2_recipe_sha256"] = "wrong"
    with pytest.raises(RuntimeError):
        module.on_load_checkpoint(saved)


def test_opt_in_factory_and_parser_defaults():
    from experiments.fmr_fre_v2 import register_models
    from experiments.fmr_fre_v2.run import parser
    from utils.model_factory import MODEL_MODULES
    register_models()
    assert MODEL_MODULES["cart_ablation_fmr_fre_v2_mutual"] == "experiments.fmr_fre_v2.model"
    args = parser().parse_args([])
    assert args.arms == ["self","mutual"] and args.epochs == 30


def test_low_ram_cpu_gradient_audit_refuses_before_model_loading(monkeypatch):
    from pathlib import Path
    from experiments.fmr_fre_v2.audit import audit_gradients
    original = Path.read_text
    monkeypatch.setattr(Path,"read_text",lambda path,*a,**kw:
        "MemAvailable: 1024 kB\n" if str(path)=="/proc/meminfo" else original(path,*a,**kw))
    with pytest.raises(MemoryError,match="available RAM"):
        audit_gradients({},device="cpu")
