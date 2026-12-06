import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.local_band_transfer_v2.operators import haar_analysis, haar_synthesis
from experiments.split_band_recovery.model import AdaIR, optimizer_groups, initialization_record
from experiments.split_band_recovery.operators import SplitBandRecovery, ARMS, AUDITS


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("shape", [(1,8,10,14), (2,8,9,11), (1,8,1,1)])
def test_shapes_and_zero_initial_payload(arm, shape):
    core = SplitBandRecovery(8, arm=arm)
    out = core(torch.randn(shape))
    assert out.shape == shape and torch.isfinite(out).all() and out.count_nonzero() == 0
    assert not hasattr(core, "dc_head")
    assert hasattr(core, "cross_outputs") == (arm != "intra")


@pytest.mark.parametrize("arm", ARMS)
def test_readouts_open_gradient_without_unused_trainable_parameters(arm):
    torch.manual_seed(21)
    core = SplitBandRecovery(8, arm=arm)
    x, target = torch.randn(1,8,10,14), torch.randn(1,8,10,14)
    optim = torch.optim.AdamW(core.parameters(), lr=1e-3)
    for step in range(2):
        optim.zero_grad()
        (core(x)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
        assert core.intra_outputs[0].weight.grad.norm() > 0
        if arm != "intra":
            assert core.cross_outputs[0].weight.grad.norm() > 0
        if step:
            assert core.intra_queries[0].weight.grad.norm() > 0
            assert core.intra_values[0].weight.grad.norm() > 0
            assert core.matching[0].weight.grad.norm() > 0
            if arm != "intra":
                assert core.cross_queries[0].weight.grad.norm() > 0
                assert core.cross_keys[0].weight.grad.norm() > 0
                assert core.cross_values[0].weight.grad.norm() > 0
        optim.step()


def opened(arm="joint"):
    torch.manual_seed(7)
    core = SplitBandRecovery(8, arm=arm)
    with torch.no_grad():
        for layers in (core.intra_outputs, getattr(core, "cross_outputs", [])):
            for layer in layers:
                layer.weight.normal_(std=.1)
    return core


def test_interventions_and_same_capacity_control():
    core = opened()
    x = torch.randn(1,8,10,14)
    normal = core(x)
    for mode in AUDITS[1:]:
        core.audit = mode
        altered = core(x)
        assert torch.isfinite(altered).all() and (altered-normal).abs().max() > 1e-6, mode
        if mode == "no_cross":
            assert core.latest_stats["cross_update_rms"] == 0
        if mode == "off":
            assert altered.count_nonzero() == 0
    local = SplitBandRecovery(8, arm="local")
    local.load_state_dict(core.state_dict(), strict=True)
    core.audit = "native"
    assert sum(p.numel() for p in local.parameters()) == sum(p.numel() for p in core.parameters())
    assert (core(x)-local(x)).abs().max() > 1e-6


def test_independent_writebacks_add_and_measure_actual_channel_scaling():
    from experiments.split_band_recovery.operators import RecoveryFre
    old = SimpleNamespace(para1=torch.linspace(.01,.8,8).reshape(1,8,1,1),
                          para2=torch.full((1,8,1,1),.02))
    fre = RecoveryFre(old)
    fre.core = opened()
    x = torch.randn(2,8,9,11)
    normal = fre(None,x)
    fre.core.audit = "no_cross"
    intra = fre(None,x)
    actual_rms = (intra-fre.para2*x).square().mean().sqrt()
    assert torch.allclose(actual_rms,fre.core.latest_stats["intra_effective_update_rms"],atol=2e-7)
    fre.core.audit = "no_intra"
    cross = fre(None,x)
    assert torch.allclose((cross-fre.para2*x).square().mean().sqrt(),
                         fre.core.latest_stats["cross_effective_update_rms"],atol=2e-7)
    assert torch.allclose(normal,intra+cross-fre.para2*x,atol=2e-6)


@pytest.mark.parametrize("arm", ARMS)
def test_constant_signed_subband_has_center_recovery_not_only_highpass(arm):
    core = opened(arm)
    coefficients = tuple(torch.randn(1,8,1,1).expand(1,8,5,7).clone() for _ in range(4))
    x = haar_synthesis(coefficients, (10,14))
    core.audit = "no_cross"
    normal = core(x)
    core.audit = "no_center"
    difference_only = core(x)
    assert normal.square().mean() > 1e-5
    assert difference_only.abs().max() < 2e-6


@pytest.mark.parametrize("arm", ["intra", "local"])
def test_local_controls_do_not_read_other_bands(arm):
    core = opened(arm)
    coefficients = tuple(torch.randn(1,8,5,7) for _ in range(4))
    x = haar_synthesis(coefficients, (10,14))
    changed = list(coefficients)
    changed[2] = torch.randn_like(changed[2])*3
    y = haar_synthesis(tuple(changed), (10,14))
    a, _ = haar_analysis(core(x))
    b, _ = haar_analysis(core(y))
    for band in (0,1,3):
        assert torch.allclose(a[band], b[band], atol=2e-6)
    assert (a[2]-b[2]).abs().max() > 1e-5


def test_signed_normalization_and_empty_neighbor_masks():
    core = SplitBandRecovery(8)
    logits = torch.randn(2,4,3,4,8,5,7)
    valid = core.valid_offsets(5,7,torch.device("cpu"))[None,None,None,None]
    weights = core.signed_weights(logits, valid, (2,4))
    assert weights.min() < 0 and weights.max() > 0
    assert torch.allclose(weights.abs().sum((2,4)), torch.ones(2,4,4,5,7))
    assert weights.masked_select(~valid.expand_as(weights)).count_nonzero() == 0
    tiny = core.signed_weights(torch.randn(1,4,3,4,8,1,1),
        core.valid_offsets(1,1,torch.device("cpu"))[None,None,None,None], (2,4))
    assert tiny.count_nonzero() == 0 and torch.isfinite(tiny).all()


@pytest.mark.parametrize("arm", ARMS)
def test_bf16_forward_and_backward(arm):
    core = opened(arm)
    x = torch.randn(2,8,9,11,requires_grad=True)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        out = core(x)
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
    return source, opts


def test_preservation_matched_initialization_backward_and_native_reload():
    source, opts = tiny_source()
    state = copy.deepcopy(source.state_dict())
    nets = {}
    for arm in ARMS:
        torch.manual_seed(18)
        nets[arm] = AdaIR(**opts,configuration="split_band_recovery_"+arm,source_state=state)
    common = set(nets["intra"].state_dict())-set(n for n in nets["intra"].state_dict() if n.startswith("_split_band_"))
    assert all(torch.equal(nets["intra"].state_dict()[n],nets["joint"].state_dict()[n]) for n in common)
    x, target = torch.rand(1,3,32,32), torch.rand(1,3,32,32)
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f"fre{i}").para1.zero_()
        expected = source.eval()(x)
        assert all(torch.equal(net.eval()(x),expected) for net in nets.values())
    for arm, net in nets.items():
        groups = optimizer_groups(net,5e-6,1e-5,5e-5)
        assert all(p.requires_grad for p in net.parameters())
        assert initialization_record(net)["independent_ll_dc_head"] is False
        assert not any(s in n for n in net.state_dict() for s in ("band_cutoff","channel_cross_","frequency_refine","dc_head"))
        optim = torch.optim.AdamW(groups)
        for step in range(2):
            optim.zero_grad()
            (net(x)-target).square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            optim.step()
        clone = AdaIR(**opts,configuration="split_band_recovery_"+arm)
        clone.load_state_dict(net.state_dict(),strict=True)
        with torch.no_grad():
            assert torch.equal(clone.eval()(x),net.eval()(x))
    with pytest.raises(RuntimeError):
        nets["local"].load_state_dict(nets["joint"].state_dict(),strict=True)


def test_raw_guard_validation_reporting_and_checkpoint_contract(tmp_path):
    import lightning.pytorch as pl
    from experiments.split_band_recovery.train import StudyExperiment
    from experiments.coherent_band_recovery.training import identity
    source, opts = tiny_source()
    module = StudyExperiment.__new__(StudyExperiment)
    pl.LightningModule.__init__(module)
    module.cfg = dict(arm="joint",seed=17,patch_size=32,train_root="synthetic-only",source_sha256="unit",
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
    saved["split_band_recipe_sha256"] = "wrong"
    with pytest.raises(RuntimeError):
        module.on_load_checkpoint(saved)


def test_opt_in_factory():
    from experiments.split_band_recovery import register_models
    from utils.model_factory import MODEL_MODULES
    register_models()
    assert MODEL_MODULES["cart_ablation_split_band_recovery_joint"] == "experiments.split_band_recovery.model"
