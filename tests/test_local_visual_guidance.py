import copy

import pytest
import torch

from experiments.local_visual_guidance.operators import DemandAFEM,redistribute,AUDITS
from experiments.local_visual_guidance.losses import target_demand,demand_loss,demand_metrics
from experiments.local_visual_guidance.model import AdaIR,MARKERS,is_core,optimizer_groups
from experiments.bottleneck_afem.model import AdaIR as Source


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def trained_afem(channels=8):
    core=DemandAFEM(channels)
    with torch.no_grad():
        core.kernel_generator.weight.normal_(std=.01)
        core.gain_generator.weight.normal_(std=.02)
    return core


def tiny():
    opts=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source=Source(**opts).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f'fre{i}').para1.fill_(.2)
            getattr(source,f'fre{i}').para2.fill_(.02)
        source.bottleneck_enhancer.afem.kernel_generator.weight.normal_(std=.001)
        source.bottleneck_enhancer.afem.gain_generator.weight.normal_(std=.01)
    return source,opts


def test_identity_center_and_dc_preserving_nontrivial_redistribution():
    kernels=torch.randn(2,7,9,7,7)
    assert torch.equal(redistribute(kernels,torch.full((2,1,7,9),.5)),kernels)
    output=redistribute(kernels,torch.rand(2,1,7,9))
    assert torch.allclose(output.sum((-2,-1)),kernels.sum((-2,-1)),atol=1e-5)
    assert (output-kernels).norm()>0
    demand=torch.rand(2,1,7,9,requires_grad=True)
    redistribute(kernels,demand).square().mean().backward()
    assert demand.grad.norm()>0 and torch.isfinite(demand.grad).all()


def test_target_abs_before_area_and_not_task_conditioned():
    gt=torch.full((1,3,8,8),.5)
    x=gt.clone();x[...,::2,:]+=.1;x[...,1::2,:]-=.1
    value=target_demand(x,gt,(1,1))
    assert torch.allclose(value,torch.full_like(value,2/3),atol=1e-6)
    assert target_demand(gt,gt,(2,2)).count_nonzero()==0


@pytest.mark.parametrize('amp',[False,True])
def test_exact_source_and_equal_initial_arms(amp):
    source,opts=tiny();state=copy.deepcopy(source.state_dict())
    nets=[]
    for arm in ('unsupervised','supervised'):
        torch.manual_seed(9)
        net=AdaIR(**opts,configuration='local_visual_guidance_'+arm,source_state=state).eval()
        for key,value in state.items():assert torch.equal(net.state_dict()[key],value),key
        for i in (1,2,3):
            assert getattr(net,f'fre{i}').state_dict().keys()==getattr(source,f'fre{i}').state_dict().keys()
        nets.append(net)
    image=torch.rand(1,3,32,40)
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):
        expected=source(image)
        for net in nets:assert torch.equal(net(image),expected)
    assert sum(p.numel() for p in nets[0].parameters())==sum(p.numel() for p in nets[1].parameters())
    with pytest.raises(RuntimeError):nets[0].load_state_dict(nets[1].state_dict())


def test_auxiliary_updates_new_head_only_and_reconstruction_reaches_it():
    source,opts=tiny();net=AdaIR(**opts,source_state=source.state_dict())
    optimizer_groups(net,5e-6,1e-5,5e-5)
    image,target=torch.rand(1,3,32,40),torch.rand(1,3,32,40)
    prediction=net(image)
    proxy=demand_loss(net,image,target)
    proxy.backward(retain_graph=True)
    assert net.bottleneck_enhancer.afem.demand_head[-1].weight.grad.norm()>0
    assert all(p.grad is None for n,p in net.named_parameters() if not is_core(n))
    net.zero_grad(set_to_none=True)
    (prediction-target).square().mean().backward()
    assert net.bottleneck_enhancer.afem.demand_head[-1].weight.grad.norm()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
    metrics=demand_metrics(net,image,target)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert metrics['demand_pearson_valid_fraction']==0


def test_opened_head_interventions_affect_actual_kernel_and_image():
    core=trained_afem();feature=torch.randn(2,8,9,13,requires_grad=True)
    with torch.no_grad():core.demand_head[-1].weight.normal_(std=.3)
    native=core(feature)
    for mode in AUDITS[1:]:
        core.demand_audit=mode
        changed=core(feature)
        assert torch.isfinite(changed).all()
        assert (changed-native).abs().max()>1e-6,mode
        assert core.latest_demand_stats['dc_preservation_error']<1e-5
    core.demand_audit='native'
    with torch.autocast('cpu',dtype=torch.bfloat16):loss=core(feature).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())


def test_budget_guard_before_io():
    from experiments.local_visual_guidance.run import parser,recipe
    args=parser().parse_args(['--batch-size','32','--accumulate-grad-batches','1'])
    with pytest.raises(ValueError,match='batch8'):recipe(args,'supervised')


@pytest.mark.parametrize('arm',['unsupervised','supervised'])
def test_lightning_synthetic_reporting_and_native_resume_contract(tmp_path,monkeypatch,arm):
    import json
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from types import SimpleNamespace
    from experiments.local_visual_guidance import train as training
    source,opts=tiny();state=source.state_dict()
    source_path=tmp_path/'source.pt';torch.save(dict(state_dict=state),source_path)
    cfg=dict(arm=arm,seed=1,init_ckpt=str(source_path),tag='smoke',epochs=1,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='smoke',
        patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},
        intervention_crops_per_task=1,updates_per_epoch=1,demand_tau=.05,demand_weight=.01)
    original_model,original_source=training.AdaIR,training.Source
    monkeypatch.setattr(training,'AdaIR',lambda **kw:original_model(**opts,**kw))
    monkeypatch.setattr(training,'Source',lambda:original_source(**opts))
    results=tmp_path/'results';results.mkdir()
    monkeypatch.setattr(training,'directories',lambda cfg:(results,tmp_path/'weights'))
    module=training.StudyExperiment(cfg)
    class Data(pl.LightningDataModule):
        start_epoch=0
        sampler=SimpleNamespace(last_iterator_epoch=0)
        def train_dataloader(self):
            return DataLoader([(['train',1,'train'],torch.rand(3,32,32),torch.rand(3,32,32))],batch_size=1)
        def val_dataloader(self):
            return DataLoader([([str(t),t,str(t)],torch.rand(3,32,32),torch.rand(3,32,32))
                               for t in (1,3,4,5,6)],batch_size=1)
    trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=1,logger=False,
        enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
        num_sanity_val_steps=-1,default_root_dir=tmp_path)
    trainer.fit(module,datamodule=Data())
    initial=json.loads((results/'initial_metrics.json').read_text())
    assert all(abs(r['delta_psnr'])<1e-8 for r in initial['tasks'].values())
    assert json.loads((results/'initial_scale_audit.json').read_text())['status']=='passed'
    history=json.loads((results/'history.json').read_text())
    assert len(history)==1 and history[0]['global_step']==1
    assert 'demand_mae' in history[0]['mechanism']
    saved={};module.on_save_checkpoint(saved);module.on_load_checkpoint(saved)
    with pytest.raises(RuntimeError):module.on_load_checkpoint(dict(saved,local_visual_guidance_recipe_sha256='wrong'))
