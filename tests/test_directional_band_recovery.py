import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.directional_band_recovery.operators import (
    DirectionalCore, DirectionStep, CoordinateProjection, RecoveryFre, ARMS, AUDITS,
    haar_analysis, haar_synthesis,
)
from experiments.directional_band_recovery.model import AdaIR, Source, optimizer_groups, MARKERS


@pytest.fixture(autouse=True)
def threads():
    count = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(count)


@pytest.mark.parametrize('shape',[(1,4,8,10),(2,3,7,9),(1,2,1,1)])
def test_signed_haar_reconstruction_and_gradients(shape):
    x = torch.randn(shape,requires_grad=True)
    bands,size = haar_analysis(x)
    actual = haar_synthesis(bands,size)
    assert actual.shape==x.shape
    assert torch.allclose(actual,x,atol=3e-7,rtol=1e-5)
    actual.sum().backward()
    assert torch.allclose(x.grad,torch.ones_like(x))


def test_haar_direction_conventions():
    x = torch.arange(8).float()[None,None,None,:].expand(1,1,6,8)
    bands,_ = haar_analysis(x)
    assert bands[1].abs().sum()>0 and bands[2].abs().sum()==0
    x = torch.arange(6).float()[None,None,:,None].expand(1,1,6,8)
    bands,_ = haar_analysis(x)
    assert bands[1].abs().sum()==0 and bands[2].abs().sum()>0


def test_direction_step_transfers_content_and_uses_subtraction():
    step = DirectionStep(8,'directional')
    plain = DirectionStep(8,'plain')
    plain.load_state_dict(step.state_dict())
    for model in (step,plain):
        with torch.no_grad():
            for unit in (model.shared,model.vertical,model.horizontal):
                unit.body[-1].weight.zero_()
                unit.body[-1].bias.zero_()
            for name,parameter in model.named_parameters():
                if 'projection' in name:
                    parameter.zero_()
    main,vertical,horizontal = (torch.full((1,8,4,6),v) for v in (2.,1.,3.))
    _,v,h,dv,dh = step(main,vertical,horizontal)
    assert torch.equal(dv,main*.5) and torch.equal(dh,main*.5)
    assert torch.equal(v,vertical-main*.5) and torch.equal(h,horizontal-main*.5)
    _,v,h,_,_ = plain(main,vertical,horizontal)
    assert torch.equal(v,vertical*1.5) and torch.equal(h,horizontal*1.5)
    _,v,h,_,_ = step(main,vertical,horizontal,'no_compensation')
    assert torch.equal(v,vertical) and torch.equal(h,horizontal)


def test_coordinate_projection_retains_the_correct_axis():
    layer = CoordinateProjection(8)
    shapes = []
    hook = layer.reduce.register_forward_pre_hook(lambda m,a:shapes.append(tuple(a[0].shape[-2:])))
    x = torch.randn(2,8,5,7)
    for axis in ('width','height',None):
        assert layer(x,axis).shape==x.shape
    hook.remove()
    assert shapes==[(5,1),(1,7),(5,7)]


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('amp',[False,True])
def test_core_odd_shapes_all_active_gradients_and_no_new_zero_exit(arm,amp):
    core = DirectionalCore(8,arm)
    x = torch.randn(2,8,7,9,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):
        actual = core(x)
    assert actual.shape==x.shape and actual.dtype==x.dtype and torch.isfinite(actual).all()
    assert not torch.allclose(actual,x)
    actual.square().mean().backward()
    for name,p in core.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    for step in core.steps:
        assert step.vertical_projection.expand.weight.grad.abs().sum()>0
        assert step.horizontal_projection.expand.weight.grad.abs().sum()>0


@pytest.mark.parametrize('arm',ARMS)
def test_interventions_reversible_and_diagnostics(arm):
    torch.manual_seed(4)
    core = DirectionalCore(8,arm)
    core.collect_diagnostics=True
    x = torch.randn(1,8,8,10)
    expected = core(x)
    assert set(core.latest_stats)=={'compensation_rms','compensation_spatial_std','band_update_rms'}
    for mode in AUDITS:
        if mode=='bypass_fre':
            continue
        core.audit_mode=mode
        result=core(x)
        assert torch.isfinite(result).all()
        if mode=='identity_restorer':
            assert torch.equal(result,x)
        if mode in ('no_compensation','shuffle_compensation','mean_compensation'):
            assert not torch.allclose(result,expected)
    core.audit_mode='native'
    assert torch.equal(core(x),expected)


OPTS=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def source_state():
    torch.manual_seed(22)
    source=Source(**OPTS)
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f'fre{i}').para1.fill_(.2)
            getattr(source,f'fre{i}').para2.fill_(.02)
    return source,copy.deepcopy(source.state_dict())


def test_equal_parameter_shapes_outside_fre_preserved_and_old_paths_absent():
    _,state=source_state()
    models=[AdaIR(**OPTS,configuration='directional_band_recovery_'+a,source_state=state) for a in ARMS]
    a,b=models
    assert [(n,p.shape) for n,p in a.named_parameters()]==[(n,p.shape) for n,p in b.named_parameters()]
    for k,v in a.state_dict().items():
        if k!=MARKERS[1]:
            assert torch.equal(v,b.state_dict()[k]),k
        if not k.startswith(('fre1.','fre2.','fre3.')) and k not in MARKERS:
            assert torch.equal(v,state[k]),k
    for model in models:
        for i in (1,2,3):
            fre=getattr(model,f'fre{i}')
            for name in ('frequency_refine','channel_cross_l','channel_cross_h','channel_cross_agg','conv1','band_cutoff'):
                assert not hasattr(fre,name)
        x=torch.rand(1,3,32,40)
        assert model(x).shape==x.shape
        with pytest.raises(RuntimeError):
            other=b if model is a else a
            model.load_state_dict(other.state_dict())


def test_optimizer_coverage_and_fitting_freeze_and_bypass_semantics():
    _,state=source_state()
    model=AdaIR(**OPTS,source_state=state)
    groups=optimizer_groups(model,5e-6,1e-5,5e-5,fitting=True)
    assert [g['name'] for g in groups]==['new_recovery']
    assert not model.fre1.para1.requires_grad and not model.patch_embed.proj.weight.requires_grad
    groups=optimizer_groups(model,5e-6,1e-5,5e-5)
    assert [g['lr'] for g in groups]==[5e-6,1e-5,5e-5]
    assert model.fre1.para1.requires_grad and model.patch_embed.proj.weight.requires_grad
    fre=model.fre1
    image,current=torch.rand(1,3,8,8),torch.randn(1,64,4,6)
    # Tiny OPTS latent channels are8*8=64.
    fre.core.audit_mode='bypass_fre'
    assert torch.equal(fre(image,current),current)
    fre.core.audit_mode='identity_restorer'
    assert torch.equal(fre(image,current),fre.para1*fre.output(current)+fre.para2*current)
    with pytest.raises(ValueError):
        model.set_intervention('native',[])


def test_native_lightning_resume_preserves_optimizer_and_epoch(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from experiments.directional_band_recovery import train as module
    from experiments.coherent_band_recovery.training import identity
    from experiments.band_channel_recovery.prepare import save
    from train_experiment import make_latest_checkpoint
    source,state=source_state()
    source_path=tmp_path/'source.pt'
    torch.save(dict(state_dict=state),source_path)
    cfg=dict(arm='directional',seed=1,init_ckpt=str(source_path),tag='smoke',epochs=2,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='synthetic',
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
    assert [g['lr'] for g in out['optimizer_states'][0]['param_groups']]==[5e-6,1e-5,5e-5]
    for slot in out['optimizer_states'][0]['state'].values():
        assert int(slot['step'])==2
    assert json.loads((tmp_path/'initial_metrics.json').read_text())['phase_epoch']==0
    assert len(json.loads((tmp_path/'history.json').read_text()))==2
    bad=copy.deepcopy(out)
    bad['directional_band_recipe_sha256']='changed'
    with pytest.raises(RuntimeError):
        resumed.on_load_checkpoint(bad)


def test_preparation_hash_and_partial_run_guards(tmp_path,monkeypatch):
    from experiments.directional_band_recovery import prepare
    from experiments.coherent_band_recovery.training import identity
    from utils.evaluation_progress import atomic_json,file_digest
    cfg=dict(arm='plain')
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
    with pytest.raises(RuntimeError):prepare.verified_prepared(dict(arm='directional'))


def test_cli_dry_run_both_arms_has_no_training_or_results(tmp_path):
    import subprocess
    import sys
    from experiments.cross_band_kernel.run import LISTS
    from experiments.directional_band_recovery.run import ROOT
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
    result=subprocess.run([sys.executable,'-m','experiments.directional_band_recovery.run',
        '--dry-run','--init-ckpt',str(source),'--train-root',str(train),'--lists-root',str(lists),
        '--tag',tag],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert '30 NEW epochs EACH; 60 total arm-epochs' in result.stdout
    assert '384 updates/epoch' in result.stdout
    assert not (ROOT/'experiment_results/directional_band_recovery'/tag).exists()
