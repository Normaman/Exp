import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery_v2.model import AdaIR,optimizer_groups,initialization_record
from experiments.joint_band_recovery_v2.operators import LocalMatchingWindow,WaveletCondition,ARMS,AUDITS


@pytest.mark.parametrize("arm",ARMS)
@pytest.mark.parametrize("shape",[(1,8,10,14),(2,8,9,11),(1,8,1,1)])
def test_v2_shapes_and_zero_readout(arm,shape):
    core = LocalMatchingWindow(8,arm=arm)
    x = torch.randn(shape)
    guide = WaveletCondition()(torch.rand(shape[0],3,13,17),shape[-2:])
    y = core(x,guide)
    assert y.shape == x.shape and torch.isfinite(y).all() and y.count_nonzero() == 0
    assert core.value_width == shape[1]


@pytest.mark.parametrize("arm",ARMS)
def test_v2_gradient_opens_values_matching_and_bias(arm):
    torch.manual_seed(8)
    core = LocalMatchingWindow(8,arm=arm)
    guide = WaveletCondition()
    image,x,target = torch.rand(1,3,16,20),torch.randn(1,8,10,14),torch.randn(1,8,10,14)
    optimizer = torch.optim.AdamW([*core.parameters(),*guide.parameters()],lr=1e-3)
    for step in range(2):
        optimizer.zero_grad()
        (core(x,guide(image,x.shape[-2:]))-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in [*core.parameters(),*guide.parameters()])
        assert core.outputs[0].weight.grad.norm() > 0
        if step == 0:
            assert core.qk.weight.grad.norm() == 0
        else:
            assert core.qk.weight.grad.norm() > 0
            assert core.values[0].weight.grad.norm() > 0
            if arm != "wide":
                assert core.matching[0].weight.grad.norm() > 0
                if arm == "match":
                    assert core.condition_qk.weight.grad.norm() == 0
                else:
                    assert core.condition_qk.weight.grad.norm() > 0
                    assert core.condition_strength.grad.norm() > 0
                    assert guide.embed[0].weight.grad.norm() > 0
        optimizer.step()


def opened_core():
    torch.manual_seed(19)
    core = LocalMatchingWindow(8)
    with torch.no_grad():
        for output in core.outputs:
            output.weight.normal_(std=.1)
    return core


def test_v2_rgb_changes_bias_not_content_qk_and_interventions():
    core = opened_core()
    x,guide = torch.randn(1,8,10,14),torch.randn(1,4,24,5,7)
    content = []
    hook = core.qk.register_forward_hook(lambda m,i,o:content.append(o.detach().clone()))
    native = core(x,guide)
    changed = core(x,guide.roll(2,-1))
    hook.remove()
    assert torch.equal(content[0],content[1])
    assert (native-changed).abs().max() > 1e-6
    for mode in AUDITS[1:]:
        core.audit = mode
        y = core(x,guide)
        assert torch.isfinite(y).all()
        assert (native-y).abs().max() > 1e-6,mode
        if mode == "no_cross":
            assert core.latest_stats["cross_band_mass"] == 0
    core.audit = "no_condition"
    assert torch.equal(core(x,guide),core(x,guide.roll(2,-1)))


def test_v2_shared_and_no_condition_ablation_same_capacity():
    core = opened_core()
    x,guide = torch.randn(1,8,10,14),torch.randn(1,4,24,5,7)
    for arm,audit in (("shared","shared_condition"),("match","no_condition")):
        control = LocalMatchingWindow(8,arm=arm)
        control.load_state_dict(core.state_dict(),strict=True)
        core.audit = audit
        assert sum(p.numel() for p in core.parameters()) == sum(p.numel() for p in control.parameters())
        assert torch.equal(control(x,guide),core(x,guide))


def tiny_source():
    opts = dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source = Source(**opts)
    with torch.no_grad():
        for level in (1,2,3):
            getattr(source,f"fre{level}").para1.fill_(.2)
            getattr(source,f"fre{level}").para2.fill_(.01*level)
    return source,opts


def test_v2_source_preservation_reload_and_two_backward_steps():
    from experiments.joint_band_recovery.model import AdaIR as V1
    source,opts = tiny_source()
    state = copy.deepcopy(source.state_dict())
    net = AdaIR(**opts,source_state=state)
    groups = optimizer_groups(net,5e-6,1e-5,5e-5)
    assert all(p.requires_grad for p in net.parameters())
    assert initialization_record(net)["value_widths"] == [64,32,16]
    x,target = torch.rand(1,3,32,32),torch.rand(1,3,32,32)
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f"fre{i}").para1.zero_()
        assert torch.equal(net.eval()(x),source.eval()(x))
        assert torch.equal(net(x),V1(**opts,source_state=state).eval()(x))
    optimizer = torch.optim.AdamW(groups)
    for _ in range(2):
        optimizer.zero_grad()
        (net(x)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        optimizer.step()
    assert net.fre1.core.matching[0].weight.grad.norm() > 0
    assert net.fre1.core.condition_qk.weight.grad.norm() > 0
    clone = AdaIR(**opts)
    clone.load_state_dict(net.state_dict(),strict=True)
    with torch.no_grad():
        assert torch.equal(clone.eval()(x),net.eval()(x))
    with pytest.raises(RuntimeError):
        AdaIR(**opts,configuration="joint_band_recovery_v2_shared").load_state_dict(net.state_dict())


def test_v2_bf16_backward():
    core = opened_core()
    guide = WaveletCondition()
    x,image = torch.randn(1,8,10,14,requires_grad=True),torch.rand(1,3,16,20,requires_grad=True)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        y = core(x,guide(image,x.shape[-2:]))
        loss = y.float().square().mean()
    loss.backward()
    assert torch.isfinite(y).all() and x.grad.norm() > 0 and image.grad.norm() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in [*core.parameters(),*guide.parameters()])


def test_v2_full_initial_audit_training_and_checkpoint_contract(tmp_path):
    import lightning.pytorch as pl
    from experiments.joint_band_recovery_v2.train import StudyExperiment
    from experiments.coherent_band_recovery.training import identity
    source,opts = tiny_source()
    module = StudyExperiment.__new__(StudyExperiment)
    pl.LightningModule.__init__(module)
    module.cfg = dict(arm="proposal",seed=17,patch_size=32,train_root="synthetic-only",
        source_sha256="unit",lists_sha256={},code_sha256={},epochs=20,backbone_lr=5e-6,
        retained_lr=1e-5,new_lr=5e-5,audit_crops_per_task=10)
    module.net = AdaIR(**opts,source_state=source.state_dict())
    object.__setattr__(module,"_reference",source.eval().requires_grad_(False))
    module.results = tmp_path/"results";module.results.mkdir()
    module.checkpoints = tmp_path/"weights";module.history_path = module.results/"history.json"
    module.history = [];module.trainability = {};module._gradient_epoch = None
    optimizer_groups(module.net,5e-6,1e-5,5e-5)
    module.initialization = initialization_record(module.net)
    module._validation_handles = []
    module._trainer = SimpleNamespace(sanity_checking=True,current_epoch=0,global_step=0)
    module.log = lambda *a,**kw:None
    module.on_fit_start();module.on_validation_epoch_start()
    with torch.inference_mode():
        for index,task in enumerate((1,3,4,5,6)):
            x = torch.rand(1,3,32,32)
            module.validation_step(([[str(task)],torch.tensor([task]),[str(task)]],x,x*.9),index)
        module.on_validation_epoch_end()
    report = json.loads((module.results/"initial_scale_audit.json").read_text())
    assert report["status"] == "passed" and report["optimizer_updates"] == 0
    assert report["recipe_sha256"] == identity(module.cfg) and not module._validation_handles
    saved = {};module.on_save_checkpoint(saved);module.on_load_checkpoint(saved)
    assert "joint_band_v2_recipe_sha256" in saved
    saved["joint_band_v2_recipe_sha256"] = "wrong"
    with pytest.raises(RuntimeError):module.on_load_checkpoint(saved)


def test_v2_opt_in_factory_registration():
    from experiments.joint_band_recovery_v2 import register_models
    from utils.model_factory import MODEL_MODULES
    register_models()
    assert MODEL_MODULES["cart_ablation_joint_band_recovery_v2_proposal"] == "experiments.joint_band_recovery_v2.model"
