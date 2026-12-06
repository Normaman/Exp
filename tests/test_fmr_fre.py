import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.fmr_fre.operators import ARMS, AUDITS, MutualRevision, MutualRevisionRecovery, RecoveryFre
from experiments.fmr_fre.model import AdaIR, initialization_record, optimizer_groups


@pytest.fixture(autouse=True)
def limited_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("shape", [(1,8,10,14), (2,8,9,11), (1,8,1,1)])
def test_shapes_and_initialization(arm, shape):
    core = MutualRevisionRecovery(8, arm)
    out = core(torch.randn(shape[0],3,13,17), torch.randn(shape))
    assert out.shape == shape and torch.isfinite(out).all() and out.count_nonzero() == 0
    assert len(core.revisions) == 3


@pytest.mark.parametrize("arm", ARMS)
def test_open_readout_and_gradient_coverage(arm):
    torch.manual_seed(21)
    core = MutualRevisionRecovery(8, arm)
    image, x, target = torch.randn(2,3,13,17), torch.randn(2,8,9,11), torch.randn(2,8,9,11)
    optimizer = torch.optim.AdamW(core.parameters(), lr=1e-3)
    for step in range(2):
        optimizer.zero_grad()
        (core(image,x)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
        assert core.readout.weight.grad.norm() > 0
        if step:
            assert core.stem[0].weight.grad.norm() > 0
            assert core.prior[0].weight.grad.norm() > 0
            for block in core.revisions:
                assert block.r_to_b.q.weight.grad.norm() > 0
                assert block.b_to_r.v.weight.grad.norm() > 0
                if arm != "no_feedback":
                    assert block.feedback[0].weight.grad.norm() > 0
        optimizer.step()


def opened(arm="full"):
    torch.manual_seed(7)
    core = MutualRevisionRecovery(8,arm)
    with torch.no_grad():
        core.readout.weight.normal_(std=.05)
    return core


def test_interventions_and_exact_edge_controls():
    core = opened()
    image, x = torch.randn(2,3,13,17), torch.randn(2,8,9,11)
    normal = core(image,x)
    values = {}
    for mode in AUDITS[1:]:
        core.audit = mode
        values[mode] = core(image,x)
        assert torch.isfinite(values[mode]).all()
        assert (values[mode]-normal).abs().max() > 1e-6, mode
    assert values["off"].count_nonzero() == 0
    for arm, mode in (("self","no_mutual"),("no_feedback","no_feedback")):
        control = MutualRevisionRecovery(8,arm)
        control.load_state_dict(core.state_dict(), strict=True)
        assert sum(p.numel() for p in control.parameters()) == sum(p.numel() for p in core.parameters())
        assert torch.equal(control(image,x), values[mode])


def test_no_prior_removes_both_observation_and_initial_prior_path():
    core = opened()
    core.audit = "no_prior"
    x = torch.randn(1,8,10,14)
    a = core(torch.randn(1,3,19,21),x)
    b = core(torch.randn(1,3,19,21)*8,x)
    assert torch.equal(a,b)


def test_crm_order_uses_updated_background_and_has_live_last_feedback():
    block = MutualRevision(16)
    a,r,b = [torch.randn(1,16,5,7,requires_grad=True) for _ in range(3)]
    recorded = {}
    h1 = block.r_to_b.register_forward_hook(lambda module,inputs,out: recorded.update(first_source=inputs[0].detach()))
    h2 = block.b_to_r.register_forward_pre_hook(lambda module,inputs: recorded.update(second_source=inputs[0].detach()))
    a2,r2,b2 = block(a,r,b)
    h1.remove(); h2.remove()
    assert torch.equal(recorded["second_source"],b2.detach())
    (a2.square().mean()+r2.square().mean()+b2.square().mean()).backward()
    assert block.feedback[0].weight.grad.norm() > 0
    assert all(p.grad is not None for p in block.parameters())


@pytest.mark.parametrize("arm", ARMS)
def test_bf16_finite(arm):
    core = opened(arm)
    x = torch.randn(2,8,9,11,requires_grad=True)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        out = core(torch.randn(2,3,13,17),x)
        loss = out.square().mean()
    loss.backward()
    assert torch.isfinite(out).all() and x.grad.norm() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())


def tiny_source():
    opts = dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source = Source(**opts)
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f"fre{i}").para1.fill_(.2)
            getattr(source,f"fre{i}").para2.fill_(.01*i)
    return source,opts


def test_source_preservation_all_scales_matched_rng_and_native_reload():
    source,opts = tiny_source()
    state = copy.deepcopy(source.state_dict())
    nets = {}
    for arm in ARMS:
        torch.manual_seed(18)
        nets[arm] = AdaIR(**opts,configuration="fmr_fre_"+arm,source_state=state)
    common = {k:v for k,v in nets["full"].state_dict().items() if not k.startswith("_fmr_")}
    assert all(torch.equal(net.state_dict()[k],v) for net in nets.values() for k,v in common.items())
    for name,value in state.items():
        if not name.startswith(("fre1.","fre2.","fre3.")):
            assert torch.equal(nets["full"].state_dict()[name],value)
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
        assert record["source_fre_internal_tensors_loaded"] == 0
        assert not any(s in n for n in net.state_dict() for s in ("band_cutoff","channel_cross_","frequency_refine"))
        (net(x)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        clone = AdaIR(**opts,configuration="fmr_fre_"+arm)
        clone.load_state_dict(net.state_dict(),strict=True)
        with torch.no_grad():
            assert torch.equal(net.eval()(x),clone.eval()(x))
    with pytest.raises(RuntimeError):
        nets["self"].load_state_dict(nets["full"].state_dict(),strict=True)


def test_writeback_preserves_learned_nonunit_scales():
    old = SimpleNamespace(para1=torch.full((8,1,1),.2),para2=torch.full((8,1,1),.01))
    fre = RecoveryFre(old)
    x,image = torch.randn(2,8,9,11),torch.randn(2,3,13,17)
    assert torch.equal(fre(image,x),old.para2*x)
    fre.core = opened()
    result = fre(image,x)
    assert torch.allclose((result-old.para2*x).square().mean().sqrt(),fre.core.latest_stats["effective_update_rms"])


def test_opt_in_factory():
    from experiments.fmr_fre import register_models
    from utils.model_factory import MODEL_MODULES
    register_models()
    assert MODEL_MODULES["cart_ablation_fmr_fre_full"] == "experiments.fmr_fre.model"


def test_structure_proxies_fixed_regions_and_flat_edge_case():
    from experiments.fmr_fre.structure_metrics import fixed_regions,region_metrics
    x = torch.rand(1,3,13,17)
    target = x*.9
    regions,grad = fixed_regions(x,target)
    clean = region_metrics(target,target,regions,grad)
    assert all(v == 0 for v in clean.values())
    assert region_metrics(x,target,regions,grad)["affected_pixel_mse"] > 0
    flat = torch.ones(1,3,13,17)*.5
    regions,grad = fixed_regions(flat,flat)
    assert not regions["keep"].any()
    assert "keep_gradient_mae" not in region_metrics(flat,flat,regions,grad)

def test_raw_guard_validation_reporting_and_checkpoint_contract(tmp_path):
    import lightning.pytorch as pl
    from experiments.fmr_fre.train import StudyExperiment
    from experiments.coherent_band_recovery.training import identity
    source, opts = tiny_source()
    module = StudyExperiment.__new__(StudyExperiment)
    pl.LightningModule.__init__(module)
    module.cfg = dict(arm="full",seed=17,patch_size=32,train_root="synthetic-only",source_sha256="unit",
        lists_sha256={},code_sha256={},epochs=30,backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,audit_crops_per_task=1)
    module.net = AdaIR(**opts,source_state=source.state_dict())
    object.__setattr__(module,"_reference",source.eval().requires_grad_(False))
    module.results = tmp_path/"results"
    module.results.mkdir()
    module.checkpoints = tmp_path/"weights"
    module.history_path = module.results/"history.json"
    module.history = []
    module.trainability = {}
    module._gradient_epoch = None
    module._validation_handles = []
    optimizer_groups(module.net,5e-6,1e-5,5e-5)
    module.initialization = initialization_record(module.net)
    module._trainer = SimpleNamespace(sanity_checking=True,current_epoch=0,global_step=0)
    module.log = lambda *a,**kw: None
    module.on_fit_start()
    module.on_validation_epoch_start()
    with torch.inference_mode():
        for i, task in enumerate((1,3,4,5,6)):
            x = torch.rand(1,3,32,32)
            module.validation_step(([[str(task)],torch.tensor([task]),[str(task)]],x,x*.9),i)
        module.on_validation_epoch_end()
    report = json.loads((module.results/"initial_scale_audit.json").read_text())
    assert report["status"] == "passed" and report["optimizer_updates"] == 0
    assert report["recipe_sha256"] == identity(module.cfg) and not module._validation_handles
    saved = {}
    module.on_save_checkpoint(saved)
    module.on_load_checkpoint(saved)
    saved["fmr_recipe_sha256"] = "wrong"
    with pytest.raises(RuntimeError):
        module.on_load_checkpoint(saved)
