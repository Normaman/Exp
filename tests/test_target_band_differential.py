import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.target_band_differential.model import AdaIR,optimizer_groups,initialization_record
from experiments.target_band_differential.operators import DifferentialTransport,local_moments,ARMS,AUDITS


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('shape',[(1,8,10,14),(2,8,9,11),(1,8,1,1)])
def test_shapes_and_zero_initial_payload(arm,shape):
    core=DifferentialTransport(8,arm=arm)
    x=torch.randn(shape)
    y=core(x)
    assert y.shape==x.shape and torch.isfinite(y).all() and y.count_nonzero()==0
    assert core.value_width==8


@pytest.mark.parametrize('arm',ARMS)
def test_readouts_open_transport_gradient(arm):
    torch.manual_seed(31)
    core=DifferentialTransport(8,arm=arm)
    x,target=torch.randn(1,8,10,14),torch.randn(1,8,10,14)
    optim=torch.optim.AdamW(core.parameters(),lr=1e-3)
    for step in range(2):
        optim.zero_grad()
        (core(x)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
        assert core.outputs[1].weight.grad.norm()>0
        assert core.dc_head.weight.grad.norm()>0
        if step==0:
            assert core.queries[0].weight.grad.norm()==0
        else:
            assert core.queries[0].weight.grad.norm()>0
            assert core.keys[0].weight.grad.norm()>0
            assert core.values[0].weight.grad.norm()>0
            assert core.matching[0].weight.grad.norm()>0
            assert core.kernel_bias.grad.norm()>0
        optim.step()


def open_core(arm='proposal'):
    torch.manual_seed(7)
    core=DifferentialTransport(8,arm=arm)
    with torch.no_grad():
        for layer in (*core.outputs,core.dc_head):
            layer.weight.normal_(std=.1)
    return core


def test_interventions_and_same_parameter_ablations():
    core=open_core()
    x=torch.randn(1,8,10,14)
    native=core(x)
    for mode in AUDITS[1:]:
        core.audit=mode
        y=core(x)
        assert torch.isfinite(y).all() and (native-y).abs().max()>1e-6,mode
        if mode=='no_cross':assert core.latest_stats['cross_band_abs_weight']==0
        if mode=='positive_kernel':assert core.latest_stats['negative_weight_fraction']==0
        if mode=='off':assert y.count_nonzero()==0
    for arm,audit in [('raw','raw_values'),('uncalibrated','no_calibration'),('positive','positive_kernel')]:
        control=DifferentialTransport(8,arm=arm)
        control.load_state_dict(core.state_dict(),strict=True)
        core.audit=audit
        assert torch.equal(control(x),core(x))
        assert sum(p.numel() for p in core.parameters())==sum(p.numel() for p in control.parameters())


def test_signed_kernels_are_bounded_masked_and_target_specific():
    core=DifferentialTransport(8)
    allowed=core.allowed(5,7,torch.device('cpu'))
    logits=torch.randn(2,4,4,4,9,5,7)
    weights=core.normalize_weights(logits,allowed)
    assert weights.min()<0 and weights.max()>0
    assert torch.allclose(weights.abs().sum((2,4)),torch.ones(2,4,4,5,7))
    assert weights.masked_select(~allowed.expand_as(weights)).count_nonzero()==0
    # 1x1 has no non-center neighbor; zero transport is finite, not NaN.
    tiny=core.normalize_weights(torch.randn(1,4,4,4,9,1,1),core.allowed(1,1,torch.device('cpu')))
    assert torch.isfinite(tiny).all() and tiny.count_nonzero()==0


def test_local_calibration_and_constant_detail_dc_split():
    x=torch.randn(2,4,8,5,7)
    mean,scale=local_moments(x)
    shifted_mean,shifted_scale=local_moments(x+2)
    assert torch.allclose(shifted_mean,mean+2,atol=2e-6)
    assert torch.allclose(scale,shifted_scale,atol=3e-6)
    core=open_core()
    constant=torch.ones(1,8,10,14)
    core.audit='no_dc'
    out=core(constant)
    assert out.abs().max()<1e-6
    core.audit='native'
    assert core(constant).abs().max()>1e-6


def tiny_source():
    opts=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source=Source(**opts)
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f'fre{i}').para1.fill_(.2)
            getattr(source,f'fre{i}').para2.fill_(.01*i)
    return source,opts


def test_source_preservation_two_backwards_and_strict_reload():
    source,opts=tiny_source();state=copy.deepcopy(source.state_dict())
    net=AdaIR(**opts,source_state=state)
    groups=optimizer_groups(net,5e-6,1e-5,5e-5)
    assert all(p.requires_grad for p in net.parameters())
    assert initialization_record(net)['value_widths']==[64,32,16]
    assert not any(s in n for n in net.state_dict() for s in ('band_cutoff','channel_cross_','frequency_refine'))
    x,target=torch.rand(1,3,32,32),torch.rand(1,3,32,32)
    with torch.no_grad():
        for i in (1,2,3):getattr(source,f'fre{i}').para1.zero_()
        assert torch.equal(net.eval()(x),source.eval()(x))
    optim=torch.optim.AdamW(groups)
    for step in range(2):
        optim.zero_grad();(net(x)-target).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        if step:assert net.fre3.core.queries[0].weight.grad.norm()>0
        optim.step()
    clone=AdaIR(**opts);clone.load_state_dict(net.state_dict(),strict=True)
    with torch.no_grad():assert torch.equal(clone.eval()(x),net.eval()(x))
    with pytest.raises(RuntimeError):
        AdaIR(**opts,configuration='target_band_differential_positive').load_state_dict(net.state_dict())


def test_bf16_finite_backward():
    core=open_core();x=torch.randn(1,8,10,14,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        output=core(x);loss=output.float().square().mean()
    loss.backward()
    assert torch.isfinite(output).all() and x.grad.norm()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())


def test_initial_validation_training_and_version_contract(tmp_path):
    import lightning.pytorch as pl
    from experiments.target_band_differential.train import StudyExperiment
    from experiments.coherent_band_recovery.training import identity
    source,opts=tiny_source()
    module=StudyExperiment.__new__(StudyExperiment);pl.LightningModule.__init__(module)
    module.cfg=dict(arm='proposal',seed=17,patch_size=32,train_root='synthetic-only',
        source_sha256='unit',lists_sha256={},code_sha256={},epochs=30,backbone_lr=5e-6,
        retained_lr=1e-5,new_lr=5e-5,audit_crops_per_task=10)
    module.net=AdaIR(**opts,source_state=source.state_dict())
    object.__setattr__(module,'_reference',source.eval().requires_grad_(False))
    module.results=tmp_path/'results';module.results.mkdir()
    module.checkpoints=tmp_path/'weights';module.history_path=module.results/'history.json'
    module.history=[];module.trainability={};module._gradient_epoch=None;module._validation_handles=[]
    optimizer_groups(module.net,5e-6,1e-5,5e-5)
    module.initialization=initialization_record(module.net)
    module._trainer=SimpleNamespace(sanity_checking=True,current_epoch=0,global_step=0)
    module.log=lambda *a,**kw:None
    module.on_fit_start();module.on_validation_epoch_start()
    with torch.inference_mode():
        for i,task in enumerate((1,3,4,5,6)):
            x=torch.rand(1,3,32,32)
            module.validation_step(([[str(task)],torch.tensor([task]),[str(task)]],x,x*.9),i)
        module.on_validation_epoch_end()
    report=json.loads((module.results/'initial_scale_audit.json').read_text())
    assert report['status']=='passed' and report['optimizer_updates']==0
    assert report['recipe_sha256']==identity(module.cfg) and not module._validation_handles
    saved={};module.on_save_checkpoint(saved);module.on_load_checkpoint(saved)
    assert 'target_band_recipe_sha256' in saved
    saved['target_band_recipe_sha256']='wrong'
    with pytest.raises(RuntimeError):module.on_load_checkpoint(saved)


def test_factory_registration_is_opt_in():
    from experiments.target_band_differential import register_models
    from utils.model_factory import MODEL_MODULES
    register_models()
    assert MODEL_MODULES['cart_ablation_target_band_differential_proposal']=='experiments.target_band_differential.model'
