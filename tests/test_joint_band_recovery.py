import copy

import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.joint_band_recovery.operators import JointBandWindow,WaveletCondition,AUDITS
from experiments.joint_band_recovery.model import AdaIR,optimizer_groups


@pytest.mark.parametrize("shape",[(1,8,10,14),(1,8,9,11),(1,8,1,1)])
def test_shapes_finite_and_one_zero_readout(shape):
    core = JointBandWindow(8)
    x = torch.randn(*shape)
    guide = WaveletCondition()(torch.rand(shape[0],3,13,17),shape[-2:])
    assert guide.shape == (shape[0],4,24,(shape[-2]+1)//2,(shape[-1]+1)//2)
    y = core(x,guide)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert y.count_nonzero() == 0


def test_single_head_opens_attention_and_condition_gradients():
    torch.manual_seed(31)
    core = JointBandWindow(8)
    x,target = torch.randn(1,8,10,14),torch.randn(1,8,10,14)
    guide = torch.randn(1,4,24,5,7,requires_grad=True)
    optimizer = torch.optim.AdamW(core.parameters(),lr=1e-3)
    for step in range(2):
        optimizer.zero_grad();guide.grad = None
        (core(x,guide)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
        assert core.outputs[0].weight.grad.norm() > 0
        if step == 0:
            assert core.qk.weight.grad.norm() == 0
        else:
            assert core.qk.weight.grad.norm() > 0
            assert core.values[0].weight.grad.norm() > 0
            assert guide.grad.norm() > 0
        optimizer.step()


def test_cross_band_reference_and_condition_interventions_are_wired():
    torch.manual_seed(9)
    core = JointBandWindow(8)
    with torch.no_grad():
        for output in core.outputs:
            output.weight.normal_(std=.05)
    x,guide = torch.randn(1,8,10,14),torch.randn(1,4,24,5,7)
    native = core(x,guide)
    for mode in AUDITS[1:]:
        core.audit = mode
        changed = core(x,guide)
        assert torch.isfinite(changed).all()
        assert (changed-native).abs().max() > 1e-6,mode
        if mode == "no_cross":
            assert core.latest_stats["cross_band_mass"] == 0
    # Architecture-level intra control, not a hidden separate restoration path.
    intra = JointBandWindow(8,arm="intra")
    intra.load_state_dict(core.state_dict(),strict=True)
    core.audit = "no_cross"
    assert torch.equal(intra(x,guide),core(x,guide))


def test_padding_and_shift_wrap_cannot_supply_invalid_real_keys():
    core = JointBandWindow(8)
    h,w,ph,pw,n = 5,7,8,8,4
    for shift in (0,2):
        allowed = core._allowed(h,w,ph,pw,shift,torch.device("cpu"))
        yy,xx = torch.meshgrid(torch.arange(ph),torch.arange(pw),indexing="ij")
        valid = ((yy < h)&(xx < w))[None,None,...,None].expand(1,4,-1,-1,-1)
        coords = torch.stack((yy,xx),-1)[None,None].expand(1,4,-1,-1,-1)
        if shift:
            valid = valid.roll((-shift,-shift),(2,3));coords = coords.roll((-shift,-shift),(2,3))
        flags = core._partition(valid)[...,0]
        points = core._partition(coords)
        real_pairs = flags[:,:,None]&flags[:,None,:]
        assert not (allowed & flags[:,:,None] & ~flags[:,None,:]).any()
        too_far = (points[:,:,None,:]-points[:,None,:,:]).abs().amax(-1) > n-1
        assert not (allowed & real_pairs & too_far).any()
        assert allowed.any(-1).all()


def tiny_source():
    opts = dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source = Source(**opts)
    with torch.no_grad():
        for level in (1,2,3):
            getattr(source,f"fre{level}").para1.fill_(.2)
            getattr(source,f"fre{level}").para2.fill_(.01*level)
    return source,opts


def test_complete_replacement_interface_preservation_gradients_and_reload():
    source,opts = tiny_source()
    state = copy.deepcopy(source.state_dict())
    net = AdaIR(**opts,source_state=state)
    groups = optimizer_groups(net,5e-6,1e-5,5e-5)
    assert all(p.requires_grad for p in net.parameters())
    names = net.state_dict()
    assert not any(part in name for name in names for part in ("band_cutoff","channel_cross_","frequency_refine","rate_conv"))
    for level in (1,2,3):
        fre = getattr(net,f"fre{level}")
        assert torch.equal(fre.para1,state[f"fre{level}.para1"])
        assert torch.equal(fre.para2,state[f"fre{level}.para2"])
    x,target = torch.rand(1,3,32,32),torch.rand(1,3,32,32)
    # Initial output agrees with source SKIP-ONLY, NOT the old full Fre.
    with torch.no_grad():
        for level in (1,2,3):
            getattr(source,f"fre{level}").para1.zero_()
        assert torch.equal(net.eval()(x),source.eval()(x))
    optimizer = torch.optim.AdamW(groups)
    for step in range(2):
        optimizer.zero_grad()
        (net(x)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert net.fre1.core.outputs[0].weight.grad.norm() > 0
        if step:
            assert net.fre1.core.qk.weight.grad.norm() > 0
        optimizer.step()
    clone = AdaIR(**opts)
    clone.load_state_dict(net.state_dict(),strict=True)
    with torch.no_grad():
        assert torch.equal(clone.eval()(x),net.eval()(x))
    with pytest.raises(RuntimeError):
        clone.load_state_dict(state,strict=True)


def test_bf16_operator_and_condition_backward_are_finite():
    torch.manual_seed(13)
    core = JointBandWindow(8)
    with torch.no_grad():
        for layer in core.outputs:
            layer.weight.normal_(std=.03)
    image = torch.rand(1,3,16,20,requires_grad=True)
    current = torch.randn(1,8,10,14,requires_grad=True)
    encoder = WaveletCondition()
    with torch.autocast("cpu",dtype=torch.bfloat16):
        condition = encoder(image,current.shape[-2:])
        output = core(current,condition)
        loss = output.float().square().mean()
    loss.backward()
    assert torch.isfinite(output).all()
    assert image.grad is not None and image.grad.norm() > 0
    assert current.grad is not None and torch.isfinite(current.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())


def test_initial_validation_audit_and_train_start_contract(tmp_path):
    import json
    from types import SimpleNamespace
    import lightning.pytorch as pl
    from experiments.joint_band_recovery.train import StudyExperiment
    from experiments.coherent_band_recovery.training import identity
    from experiments.joint_band_recovery.model import initialization_record

    source,opts = tiny_source()
    module = StudyExperiment.__new__(StudyExperiment)
    pl.LightningModule.__init__(module)
    module.cfg = dict(arm="joint",seed=17,patch_size=32,train_root="synthetic-unit-only",
        source_sha256="unit-only",lists_sha256={},code_sha256={},epochs=20,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,audit_crops_per_task=10)
    module.net = AdaIR(**opts,source_state=source.state_dict())
    object.__setattr__(module,"_reference",source.eval().requires_grad_(False))
    module.results = tmp_path/"proposal";module.results.mkdir()
    module.checkpoints = tmp_path/"weights";module.history_path = module.results/"history.json"
    module.history = [];module.trainability = {}
    optimizer_groups(module.net,5e-6,1e-5,5e-5)
    module.initialization = initialization_record(module.net)
    module._validation_handles = []
    module._trainer = SimpleNamespace(sanity_checking=True,current_epoch=0,global_step=0)
    module.log = lambda *a,**k: None
    module.on_fit_start();module.on_validation_epoch_start()
    with torch.inference_mode():
        for index,task in enumerate((1,3,4,5,6)):
            x = torch.rand(1,3,32,32)
            metadata = [[f"synthetic-{task}"],torch.tensor([task]),[f"content-{task}"]]
            module.validation_step((metadata,x,x*.9),index)
        module.on_validation_epoch_end()
    audit = json.loads((module.results/"initial_scale_audit.json").read_text())
    metrics = json.loads((module.results/"initial_metrics.json").read_text())
    assert audit["optimizer_updates"] == 0 and audit["status"] == "passed"
    assert audit["recipe_sha256"] == identity(module.cfg)
    assert "raw_rms" in metrics["mechanism"] and "fre1_input_rms" in metrics["mechanism"]
    assert not module._validation_handles
    module._trainer.sanity_checking = False
    module._trainer.datamodule = SimpleNamespace(start_epoch=0,sampler=SimpleNamespace(last_iterator_epoch=0))
    module.on_train_start()
