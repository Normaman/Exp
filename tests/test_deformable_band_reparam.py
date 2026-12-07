import copy
import json
from types import SimpleNamespace
import pytest
import torch
from net.model_original import FreRefine
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.deformable_band_fre.operators import SampledFreRefine
from experiments.deformable_band_fre.model import AdaIR as V1
from experiments.deformable_band_reparam.operators import (
    ReparameterizedFreRefine, field_gradient_summary, ARMS, CENTER,
)
from experiments.deformable_band_reparam.model import AdaIR, optimizer_groups, is_new


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def tiny():
    opts=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source=Source(**opts).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f'fre{i}').para1.fill_(.2)
            getattr(source,f'fre{i}').para2.fill_(.02)
    return source,opts


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('shape',[(2,16,7,9),(1,16,1,1),(1,16,1,5),(1,16,5,1)])
@pytest.mark.parametrize('amp',[False,True])
def test_exact_source_initialization_and_finite_gradients(arm,shape,amp):
    torch.manual_seed(7)
    old=FreRefine(16);core=ReparameterizedFreRefine(old,arm,row_chunk=3)
    x,l,h=[torch.randn(shape) for _ in range(3)]
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):
        actual=core(x,l,h);expected=old(l,h)
    assert torch.equal(actual,expected)
    (actual-torch.randn_like(actual)).square().mean().backward()
    for n,p in core.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),n
    gradients=field_gradient_summary(core)
    assert gradients['coefficient_head_weight_neighbor_norm']>0
    if shape[-1]*shape[-2]>1:
        if arm=='coupled':
            assert gradients['offset_head_weight_neighbor_norm']==0
        else:
            assert gradients['offset_head_weight_neighbor_norm']>0
            assert gradients['offset_head_bias_neighbor_norm']>0


def test_noncenter_offset_jacobian_is_open_even_with_zero_coefficients():
    torch.manual_seed(5)
    core=ReparameterizedFreRefine(FreRefine(16),'decoupled',row_chunk=3)
    value=torch.randn(1,16,7,9)
    prior=torch.ones_like(value)
    coefficients=torch.zeros(1,4,9,7,9,requires_grad=True)
    offsets=torch.zeros(1,4,9,2,7,9,requires_grad=True)
    actual=core._aggregate(value,prior,coefficients,offsets)
    assert torch.equal(actual,value)
    (actual*torch.randn_like(actual)).sum().backward()
    neighbors=[j for j in range(9) if j!=CENTER]
    assert all(offsets.grad[:,:,j].abs().sum()>0 for j in neighbors)
    core.neighbor_reference_mass.zero_()
    coefficients.grad=None;offsets.grad=None
    (core._aggregate(value,prior,coefficients,offsets)*torch.randn_like(actual)).sum().backward()
    assert offsets.grad[:,:,neighbors].abs().sum()==0
    assert offsets.grad[:,:,CENTER].abs().sum()>0


def test_reference_values_not_detached_and_source_input_jacobian_preserved():
    torch.manual_seed(8)
    old=FreRefine(16);core=ReparameterizedFreRefine(old,'decoupled',row_chunk=3)
    x,l,h=[torch.randn(1,16,7,9,requires_grad=True) for _ in range(3)]
    actual=core(x,l,h);expected=old(l,h);probe=torch.randn_like(actual)
    a=torch.autograd.grad((actual*probe).sum(),(x,l,h),retain_graph=True)
    b=torch.autograd.grad((expected*probe).sum(),(l,h))
    assert a[0].abs().sum()==0
    for actual_grad,expected_grad in zip(a[1:],b):
        assert torch.allclose(actual_grad,expected_grad,atol=1e-7,rtol=1e-6)


def opened(arm='decoupled'):
    core=ReparameterizedFreRefine(FreRefine(16),arm,row_chunk=3)
    with torch.no_grad():
        core.sampling.coefficient_head.weight.normal_(std=.03)
        core.sampling.offset_head.weight.normal_(std=.03)
    return core


def test_coupled_matches_v1_for_nonzero_fields_and_all_gradients():
    core=opened('coupled')
    old=SampledFreRefine(FreRefine(16),'deformable',row_chunk=3)
    old.load_state_dict({k:v for k,v in core.state_dict().items() if k!='neighbor_reference_mass'})
    x,l,h=[torch.randn(2,16,7,9) for _ in range(3)]
    actual,expected=core(x,l,h),old(x,l,h)
    assert torch.equal(actual,expected)
    probe=torch.randn_like(actual)
    (actual*probe).sum().backward();(expected*probe).sum().backward()
    for n,p in core.named_parameters():
        assert torch.equal(p.grad,dict(old.named_parameters())[n].grad),n


def test_chunk_recomputation_and_batch_group_independence():
    core=opened()
    x,l,h=[torch.randn(2,16,7,9) for _ in range(3)]
    actual=core(x,l,h);actual.square().mean().backward()
    gradients={n:p.grad.clone() for n,p in core.named_parameters()}
    core.zero_grad(set_to_none=True);core.row_chunk=100
    expected=core(x,l,h);expected.square().mean().backward()
    assert torch.allclose(actual,expected,atol=1e-6)
    for n,p in core.named_parameters():
        assert torch.allclose(gradients[n],p.grad,atol=2e-6,rtol=2e-5),n
    value=torch.randn(2,16,7,9);prior=torch.ones_like(value)
    coefficients=torch.randn(2,4,9,7,9)*.03;offsets=torch.randn(2,4,9,2,7,9)*.1
    a=core._aggregate(value,prior,coefficients,offsets)
    b=torch.cat([core._aggregate(value[i:i+1],prior[i:i+1],coefficients[i:i+1],offsets[i:i+1]) for i in range(2)])
    assert torch.equal(a,b)
    changed=value.clone();changed[:,4:8]+=10
    c=core._aggregate(changed,prior,coefficients,offsets)
    assert torch.equal(a[:,:4],c[:,:4]) and torch.equal(a[:,8:],c[:,8:])


def test_fixed_reference_is_not_moved_and_interventions_are_explicit():
    core=opened();old=copy.deepcopy(core);old.neighbor_reference_mass.zero_()
    x,l,h=[torch.randn(1,16,7,9) for _ in range(3)]
    native=core(x,l,h)
    for mode in ('zero_offsets','mean_offsets','shuffle_offsets','zero_coefficients',
                 'center_only','no_condition','shuffle_condition','no_reparam'):
        core.audit_mode=mode
        assert (core(x,l,h)-native).abs().max()>1e-6,mode
    core.audit_mode='no_reparam'
    assert torch.equal(core(x,l,h),old(x,l,h))
    core.audit_mode='zero_offsets';old.audit_mode='zero_offsets'
    assert torch.equal(core(x,l,h),old(x,l,h))
    core.audit_mode='center_only'
    source=FreRefine(16)
    source.load_state_dict({k:v for k,v in core.state_dict().items() if k in source.state_dict()})
    assert torch.equal(core(x,l,h),source(l,h))
    core.audit_mode='native';core.collect_diagnostics=True;core(x,l,h)
    assert all(torch.isfinite(v) for v in core.latest_stats.values())


@pytest.mark.parametrize('arm',ARMS)
def test_full_tiny_source_preservation_and_all_scale_neighbor_gradients(arm):
    source,opts=tiny();state=source.state_dict()
    torch.manual_seed(20261013)
    net=AdaIR(**opts,configuration='deformable_band_reparam_'+arm,source_state=state)
    optimizer_groups(net,5e-6,1e-5,5e-5)
    for k,v in state.items():assert torch.equal(net.state_dict()[k],v),k
    x=torch.rand(1,3,32,40)
    assert torch.equal(net.eval()(x),source(x))
    net.train();(net(x)-torch.rand_like(x)).square().mean().backward()
    for n,p in net.named_parameters():
        if p.requires_grad:assert p.grad is not None and torch.isfinite(p.grad).all(),n
        else:assert p.grad is None,n
    for i in (1,2,3):
        summary=field_gradient_summary(getattr(net,f'fre{i}').frequency_refine)
        if arm=='decoupled':assert summary['offset_head_weight_neighbor_norm']>0,i
        else:assert summary['offset_head_weight_neighbor_norm']==0,i


def test_arm_topology_active_count_seed_native_markers_and_v1_control():
    source,opts=tiny();state=source.state_dict();models=[]
    for arm in ARMS:
        torch.manual_seed(20261013)
        net=AdaIR(**opts,configuration='deformable_band_reparam_'+arm,source_state=state)
        optimizer_groups(net,5e-6,1e-5,5e-5);models.append(net)
    a,b=models
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())
    assert sum(p.numel() for p in a.parameters() if p.requires_grad)==sum(p.numel() for p in b.parameters() if p.requires_grad)
    for n,p in a.named_parameters():assert torch.equal(p,dict(b.named_parameters())[n]),n
    torch.manual_seed(20261013)
    v1=V1(**opts,configuration='deformable_band_fre_deformable',source_state=state)
    for n,p in a.named_parameters():assert torch.equal(p,dict(v1.named_parameters())[n]),n
    with pytest.raises(RuntimeError,match='arm/version'):b.load_state_dict(a.state_dict())
    tampered=dict(b.state_dict());tampered['fre1.frequency_refine.neighbor_reference_mass']=torch.tensor(0.)
    with pytest.raises(RuntimeError,match='reference mass'):b.load_state_dict(tampered)
    from experiments.deformable_band_reparam.run import parser,recipe
    args=parser().parse_args([])
    assert args.epochs==10 and args.arms==['decoupled']
    args.batch_size,args.accumulate_grad_batches=32,1
    with pytest.raises(ValueError,match='batch8'):recipe(args,'decoupled')


@pytest.mark.parametrize('arm',ARMS)
def test_synthetic_lightning_reports_gradient_and_native_resume(tmp_path,monkeypatch,arm):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from experiments.deformable_band_reparam import train as training
    source,opts=tiny();state=source.state_dict()
    path=tmp_path/'source.pt';torch.save(dict(state_dict=state),path)
    epochs=5 if arm=='decoupled' else 1
    cfg=dict(arm=arm,seed=1,init_ckpt=str(path),tag='smoke',epochs=epochs,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='smoke',
        patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},initial_atol=1e-6,
        intervention_crops_per_task=1,updates_per_epoch=1)
    original_model,original_source=training.AdaIR,training.Source
    monkeypatch.setattr(training,'AdaIR',lambda **kw:original_model(**opts,**kw))
    monkeypatch.setattr(training,'Source',lambda:original_source(**opts))
    result=tmp_path/'results';result.mkdir()
    monkeypatch.setattr(training,'directories',lambda cfg:(result,tmp_path/'weights'))
    module=training.StudyExperiment(cfg)
    class Data(pl.LightningDataModule):
        start_epoch=0;sampler=SimpleNamespace(last_iterator_epoch=0)
        def train_dataloader(self):
            return DataLoader([(['train',1,'key'],torch.rand(3,32,32),torch.rand(3,32,32))],batch_size=1)
        def val_dataloader(self):
            return DataLoader([([str(t),t,str(t)],torch.rand(3,32,32),torch.rand(3,32,32)) for t in (1,3,4,5,6)],batch_size=1)
    trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=epochs,logger=False,
        enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
        num_sanity_val_steps=-1,default_root_dir=tmp_path)
    trainer.fit(module,datamodule=Data())
    initial=json.loads((result/'initial_scale_audit.json').read_text())
    assert initial['status']=='passed' and initial['max_source_abs_error']<=1e-6
    history=json.loads((result/'history.json').read_text())
    assert len(history)==epochs and history[-1]['global_step']==epochs
    assert 'derain_source_keep_gradient_mae' in history[-1]['mechanism']
    if epochs==5:assert len(history[-1]['interventions'])==16
    summary=json.loads((result/'gradient_history.json').read_text())[0]['field_gradient_summary']
    for i in (1,2,3):
        if arm=='decoupled':assert summary[f'fre{i}']['offset_head_weight_neighbor_norm']>0
        else:assert summary[f'fre{i}']['offset_head_weight_neighbor_norm']==0
    saved={};module.on_save_checkpoint(saved);module.on_load_checkpoint(saved)
    with pytest.raises(RuntimeError):
        module.on_load_checkpoint(dict(saved,deformable_band_reparam_recipe_sha256='bad'))
