import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.wavelet_group_prior.operators import (
    ARMS, AUDITS, OFFSETS, SELF, GroupPriorCore, group_weights, group_shrink,
    soft_threshold, haar_analysis,haar_synthesis,pack_bands,unpack_bands)
from experiments.wavelet_proximal.operators import ProximalCore
from experiments.wavelet_group_prior.model import AdaIR,Source,optimizer_groups,MARKERS


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('shape',[(1,8,9,11),(2,3,7,8),(1,1,1,1)])
def test_signed_haar_pack_reconstruction(shape):
    x=torch.randn(shape,requires_grad=True)
    bands,size=haar_analysis(x)
    y=haar_synthesis(unpack_bands(pack_bands(bands)),size)
    torch.testing.assert_close(x,y)
    y.sum().backward()
    torch.testing.assert_close(x.grad,torch.ones_like(x))


@pytest.mark.parametrize('shape',[(1,32,7,9),(2,16,1,1),(1,16,1,5)])
@pytest.mark.parametrize('mode',['native','identity_groups','uniform_groups','shuffle_groups'])
def test_group_rows_valid_and_no_image_wrap(shape,mode):
    z=torch.randn(shape,requires_grad=True)
    w,valid=group_weights(z,2,mode)
    assert not w.requires_grad
    assert torch.isfinite(w).all() and (w>=0).all()
    torch.testing.assert_close(w.sum(2),torch.ones_like(w[:,:,0]))
    assert (w*(~valid)).sum()==0
    if mode=='identity_groups' or shape[-2:]==(1,1):
        torch.testing.assert_close(w[:,:,SELF],torch.ones_like(w[:,:,SELF]))
    else:
        assert w[:,:,SELF].sum()==0


def test_group_operator_identity_limit_zero_gradients_and_no_value_average():
    x=torch.randn(1,16,7,9,requires_grad=True)
    w,_=group_weights(torch.randn_like(x),2,'identity_groups')
    tau=torch.full_like(x,.2)
    y,_=group_shrink(x,tau,w,2)
    torch.testing.assert_close(y,soft_threshold(x,tau),rtol=1e-5,atol=2e-7)
    w,_=group_weights(torch.randn_like(x),2)
    actual,_=group_shrink(x,tau,w,2)
    assert torch.all(actual*x>=0) # coefficients retain their own signs
    assert torch.all(actual.abs()<=x.abs()+1e-7)
    actual.sum().backward()
    assert torch.isfinite(x.grad).all()
    zero=torch.zeros_like(x,requires_grad=True)
    out,_=group_shrink(zero,tau,w,2)
    out.sum().backward()
    assert out.abs().sum()==0 and torch.isfinite(zero.grad).all()


def test_shared_energy_can_keep_a_weak_coefficient_not_invent_its_value():
    value=torch.ones(1,4,9,9)
    value[:,:,4,4]=.2
    weights=torch.zeros(1,1,len(OFFSETS),9,9)
    weights[:,:,OFFSETS.index((0,1))]=1
    grouped,_=group_shrink(value,torch.full_like(value,.3),weights,1)
    assert soft_threshold(value,torch.full_like(value,.3))[:,:,4,4].sum()==0
    assert (grouped[:,:,4,4]>0).all() and (grouped[:,:,4,4]<.2).all()
    variable=value.clone().requires_grad_()
    coupled,_=group_shrink(variable,torch.full_like(variable,.3),weights,1)
    coupled[:,:,4,4].sum().backward()
    assert variable.grad[:,:,4,5].abs().sum()>0 # peer affects CENTER recovery


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('amp',[False,True])
@pytest.mark.parametrize('shape',[(1,8,7,9),(1,3,1,1)])
def test_forward_backward_all_active_gradients(arm,amp,shape):
    core=GroupPriorCore(shape[1],arm)
    for p in core.priors.parameters():p.requires_grad_(arm!='pointwise')
    x=torch.randn(shape,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):y=core(x)
    assert y.shape==x.shape and y.dtype==x.dtype and torch.isfinite(y).all()
    y.square().mean().backward()
    for name,p in core.named_parameters():
        if p.requires_grad:assert p.grad is not None and torch.isfinite(p.grad).all(),name
    if arm!='pointwise':
        assert core.priors[0].body[0].weight.grad.abs().sum()>0
        assert core.priors[0].body[-1].weight.grad.abs().sum()>0


def test_pointwise_reference_unchanged_and_group_control_is_exact():
    torch.manual_seed(41)
    point=GroupPriorCore(8,'pointwise')
    old=ProximalCore(8,'conditional')
    old.load_state_dict({k:v for k,v in point.state_dict().items() if not k.startswith('priors.')})
    x=torch.randn(1,8,9,11)
    torch.testing.assert_close(point(x),old(x),rtol=0,atol=0)
    nonlinear=GroupPriorCore(8,'nonlinear')
    group=GroupPriorCore(8,'group')
    group.load_state_dict(nonlinear.state_dict())
    assert not torch.equal(nonlinear(x),group(x))
    group.audit_mode='identity_groups'
    assert torch.equal(nonlinear(x),group(x))
    group.audit_mode='no_shrink';nonlinear.audit_mode='no_shrink'
    torch.testing.assert_close(nonlinear(x),group(x),rtol=0,atol=0)


def test_group_interventions_are_effective_reversible_and_diagnostic():
    torch.manual_seed(7)
    core=GroupPriorCore(8,'group');core.collect_diagnostics=True
    x=torch.randn(1,8,11,13)
    expected=core(x)
    assert core.latest_stats['group_vs_pointwise_rms']>0
    assert core.latest_stats['nonlinear_update_rms']>0
    assert core.latest_stats['invalid_group_mass']==0
    for mode in AUDITS:
        if mode in ('native','bypass_fre'):continue
        core.audit_mode=mode;y=core(x)
        assert torch.isfinite(y).all()
        if mode=='identity_restorer':assert torch.equal(y,x)
        else:assert (y-expected).abs().max()>1e-7,mode
    core.audit_mode='native'
    assert torch.equal(core(x),expected)


OPTS=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def source_state():
    torch.manual_seed(22);source=Source(**OPTS)
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f'fre{i}').para1.fill_(.2)
            getattr(source,f'fre{i}').para2.fill_(.02)
    return source,copy.deepcopy(source.state_dict())


def test_same_tensors_carrier_preservation_optimizer_rates_and_fitting():
    _,state=source_state()
    models=[AdaIR(**OPTS,configuration='wavelet_group_prior_'+a,source_state=state) for a in ARMS]
    for model in models:
        for k,v in model.state_dict().items():
            if k!=MARKERS[1]:assert torch.equal(v,models[0].state_dict()[k]),k
            if not k.startswith(('fre1.','fre2.','fre3.')) and k not in MARKERS:assert torch.equal(v,state[k]),k
        groups=optimizer_groups(model,5e-6,1e-5,5e-5)
        ids={id(p):g['lr'] for g in groups for p in g['params']}
        assert ids[id(model.patch_embed.proj.weight)]==5e-6
        assert ids[id(model.fre1.para1)]==1e-5
        assert {ids[id(p)] for n,p in model.named_parameters() if n.startswith('bottleneck_enhancer.')}=={5e-5}
        assert all(p.requires_grad==(model.arm!='pointwise') for p in model.fre1.core.priors.parameters())
        assert ids[id(model.fre1.core.dictionary.weight)]==5e-5
        for i in (1,2,3):
            fre=getattr(model,f'fre{i}')
            assert not any(hasattr(fre,n) for n in ('frequency_refine','channel_cross_l','channel_cross_h','channel_cross_agg','conv1'))
        fit=optimizer_groups(model,5e-6,1e-5,2e-4,fitting=True)
        assert [g['name'] for g in fit]==['new_recovery']
        assert not any(p.requires_grad for p in model.fre1.core.priors.parameters())
        assert not model.fre1.para1.requires_grad
    x=torch.rand(1,3,32,40)
    with torch.no_grad():
        expected=models[0](x)
        for model in models[1:]:assert torch.equal(model(x),expected)
    for model in models:optimizer_groups(model,5e-6,1e-5,5e-5)
    b,c=models[1:]
    assert [(n,p.shape) for n,p in b.named_parameters() if p.requires_grad]==[(n,p.shape) for n,p in c.named_parameters() if p.requires_grad]
    with pytest.raises(RuntimeError):b.load_state_dict(c.state_dict())
    with pytest.raises(ValueError):c.set_intervention('native',[])


@pytest.mark.parametrize('arm',ARMS)
def test_full_model_backward_and_native_roundtrip(arm):
    _,state=source_state()
    model=AdaIR(**OPTS,configuration='wavelet_group_prior_'+arm,source_state=state)
    optimizer_groups(model,5e-6,1e-5,5e-5)
    image=torch.rand(1,3,32,40)
    with torch.autocast('cpu',dtype=torch.bfloat16):prediction=model(image)
    (prediction.float()-image).abs().mean().backward()
    for name,p in model.named_parameters():
        if p.requires_grad:assert p.grad is not None and torch.isfinite(p.grad).all(),name
    other=AdaIR(**OPTS,configuration='wavelet_group_prior_'+arm)
    other.load_state_dict(model.state_dict(),strict=True)
    with torch.no_grad():torch.testing.assert_close(other(image),model(image),rtol=0,atol=0)


def test_registry_and_cli_defaults():
    from experiments.wavelet_group_prior import register_models,run,train,evaluate,prepare
    from utils.model_factory import MODEL_MODULES
    register_models()
    assert MODEL_MODULES['cart_ablation_wavelet_group_prior_group']=='experiments.wavelet_group_prior.model'
    args=run.parser().parse_args([])
    assert args.arms==list(ARMS) and args.epochs==30 and args.carrier_adapter_lr==5e-5


def test_shared_fit_runs_once_and_float_weights_are_identical(tmp_path, monkeypatch):
    from experiments.wavelet_group_prior import prepare
    from experiments.band_channel_recovery.prepare import save
    from experiments.coherent_band_recovery.training import identity
    from utils.evaluation_progress import atomic_json, file_digest
    monkeypatch.setattr(prepare, 'directories', lambda cfg:(tmp_path/cfg['arm'], tmp_path/'weights'/cfg['arm']))
    monkeypatch.setattr(prepare, 'AdaIR', lambda **kw:AdaIR(**OPTS, **kw))
    calls = []
    def fake_fit(cfg, directory):
        calls.append(cfg['arm'])
        model = AdaIR(**OPTS, configuration='wavelet_group_prior_pointwise')
        path = directory/'prepared.pt'
        save(path, model, preparation_signature=identity(cfg), selected_fit_update=4)
        atomic_json(directory/'report.json', dict(complete=True,
            preparation_signature=identity(cfg), prepared_sha256=file_digest(path), selected_fit_update=4))
        return path
    monkeypatch.setattr(prepare, '_prepare', fake_fit)
    paths = [prepare.prepare(dict(arm=a, seed=2)) for a in ARMS]
    assert calls == ['pointwise']
    records = [json.loads((p.parent/'report.json').read_text()) for p in paths]
    assert records[0]['float_tensors_sha256'] == records[1]['float_tensors_sha256']
    assert len({r['float_tensors_sha256'] for r in records})==1
    assert len({r['common_sha256'] for r in records})==1
    for arm, path in zip(ARMS, paths):
        assert prepare.verified_prepared(dict(arm=arm, seed=2)) == path
    # Source/recipe differences must never reuse this common fit.
    with pytest.raises(RuntimeError):
        prepare.verified_prepared(dict(arm='group', seed=3))


def test_native_lightning_resume_preserves_optimizer_and_epoch(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from experiments.wavelet_group_prior import train as module
    from experiments.coherent_band_recovery.training import identity
    from experiments.band_channel_recovery.prepare import save
    from train_experiment import make_latest_checkpoint
    source,state=source_state()
    source_path=tmp_path/'source.pt'
    torch.save(dict(state_dict=state),source_path)
    cfg=dict(arm='group',seed=1,init_ckpt=str(source_path),tag='smoke',epochs=2,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,carrier_adapter_lr=5e-5,source_sha256='synthetic',
        patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},
        intervention_crops_per_task=1,updates_per_epoch=1)
    net=AdaIR(**OPTS,source_state=state)
    prepared=tmp_path/'prepared.pt'
    save(prepared,net,preparation_signature=identity(cfg),selected_fit_update=0)
    monkeypatch.setattr(module,'AdaIR',lambda **kw:AdaIR(**OPTS,**kw))
    monkeypatch.setattr(module,'Source',lambda:Source(**OPTS))
    monkeypatch.setattr(module,'directories',lambda cfg:(tmp_path,tmp_path/'weights'))
    gen=torch.Generator().manual_seed(341)
    training=[(['train',1,'key'],torch.rand(3,32,32,generator=gen),torch.rand(3,32,32,generator=gen))]
    validation=[([str(t),t,str(t)],torch.rand(3,32,32,generator=gen),torch.rand(3,32,32,generator=gen)) for t in (1,3,4,5,6)]
    class Data(pl.LightningDataModule):
        def __init__(self,start):
            super().__init__();self.start_epoch=start;self.sampler=SimpleNamespace(last_iterator_epoch=start)
        def train_dataloader(self):return DataLoader(training,batch_size=1)
        def val_dataloader(self):return DataLoader(validation,batch_size=1)
    def trainer(total):
        return pl.Trainer(accelerator='cpu',devices=1,max_epochs=total,logger=False,
            callbacks=[make_latest_checkpoint(tmp_path/'weights')],enable_progress_bar=False,
            enable_model_summary=False,num_sanity_val_steps=-1 if total==1 else 0,default_root_dir=tmp_path)
    first=module.StudyExperiment(cfg,prepared)
    trainer(1).fit(first,datamodule=Data(0))
    saved=tmp_path/'weights/last.ckpt'
    resumed=module.StudyExperiment(cfg,prepared)
    tr=trainer(2)
    tr.fit(resumed,datamodule=Data(1),ckpt_path=str(saved),weights_only=False)
    out=torch.load(saved,map_location='cpu',weights_only=False)
    assert out['epoch']==1 and out['global_step']==2 and tr.global_step==2
    assert out.get('lr_schedulers',[])==[]
    assert [g['lr'] for g in out['optimizer_states'][0]['param_groups']]==[5e-6,1e-5,5e-5,5e-5]
    for slot in out['optimizer_states'][0]['state'].values():
        assert int(slot['step'])==2
    assert json.loads((tmp_path/'initial_metrics.json').read_text())['phase_epoch']==0
    assert len(json.loads((tmp_path/'history.json').read_text()))==2
    bad=copy.deepcopy(out)
    bad['wavelet_group_prior_recipe_sha256']='changed'
    with pytest.raises(RuntimeError):
        resumed.on_load_checkpoint(bad)


def test_preparation_hash_and_partial_run_guards(tmp_path,monkeypatch):
    from experiments.wavelet_group_prior import prepare
    from experiments.coherent_band_recovery.training import identity
    from utils.evaluation_progress import atomic_json,file_digest
    cfg=dict(arm='pointwise')
    monkeypatch.setattr(prepare,'directories',lambda cfg:(tmp_path,tmp_path/'weights'))
    directory=tmp_path/'preparation'
    directory.mkdir()
    path=directory/'prepared.pt'
    torch.save(dict(dummy=1),path)
    atomic_json(directory/'report.json',dict(complete=False,preparation_signature=identity(cfg),prepared_sha256=file_digest(path)))
    with pytest.raises(RuntimeError):prepare.verified_prepared(cfg)
    with pytest.raises(RuntimeError):prepare.prepare(cfg)
    atomic_json(directory/'report.json',dict(complete=True,preparation_signature=identity(cfg),prepared_sha256=file_digest(path)))
    assert prepare.verified_prepared(cfg)==path
    with pytest.raises(RuntimeError):prepare.verified_prepared(dict(arm='group'))


def test_cli_dry_run_both_arms_has_no_training_or_results(tmp_path):
    import subprocess
    import sys
    from experiments.cross_band_kernel.run import LISTS
    from experiments.wavelet_group_prior.run import ROOT
    train=tmp_path/'Train'
    for name in ('Denoise','Derain/rainy','Derain/gt','Dehaze/synthetic','Dehaze/original',
                 'Deblur/blur','Deblur/sharp','Enhance/low','Enhance/gt'):
        (train/name).mkdir(parents=True,exist_ok=True)
    lists=tmp_path/'lists'
    for name in LISTS:
        path=lists/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('synthetic-list-for-read-only-cli-test\n')
    source=tmp_path/'source.pt'
    torch.save(dict(synthetic=True),source)
    tag='dry-run-'+tmp_path.name
    result=subprocess.run([sys.executable,'-m','experiments.wavelet_group_prior.run',
        '--dry-run','--init-ckpt',str(source),'--train-root',str(train),'--lists-root',str(lists),
        '--tag',tag],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert '30 NEW epochs EACH; 90 total arm-epochs' in result.stdout
    assert '384 updates/epoch' in result.stdout
    assert not (ROOT/'experiment_results/wavelet_group_prior'/tag).exists()
