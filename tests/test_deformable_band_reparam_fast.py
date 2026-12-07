import copy
import json
import shutil
from types import SimpleNamespace
import pytest
import torch
from net.model_original import FreRefine
from experiments.deformable_band_reparam.operators import ReparameterizedFreRefine
from experiments.deformable_band_reparam_fast.runtime import FastFreRefine,install,restore_native
from experiments.deformable_band_reparam_fast.resume import inspect_checkpoint,runtime_descriptor


@pytest.fixture(autouse=True)
def threads():
    n=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


def core(arm):
    c=ReparameterizedFreRefine(FreRefine(16),arm,row_chunk=3)
    with torch.no_grad():
        c.sampling.coefficient_head.weight.normal_(std=.03)
        c.sampling.offset_head.weight.normal_(std=.03)
    return c


def fast_core(c,chunk,recompute):
    class Holder:
        pass
    holder=Holder()
    for i in (1,2,3):setattr(holder,f'fre{i}',SimpleNamespace(frequency_refine=copy.deepcopy(c)))
    install(holder,dict(row_chunk=chunk,checkpoint_levels=[1,2,3] if recompute else []))
    return holder.fre1.frequency_refine


@pytest.mark.parametrize('arm',['coupled','decoupled'])
@pytest.mark.parametrize('chunk,recompute',[(0,False),(3,True),(5,False),(8,True)])
@pytest.mark.parametrize('amp',[False,True])
def test_runtime_outputs_gradients_and_state_keys(arm,chunk,recompute,amp):
    torch.manual_seed(9)
    old=core(arm);new=fast_core(old,chunk,recompute)
    x,l,h=[torch.randn(2,16,7,9) for _ in range(3)]
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):
        expected=old(x,l,h);actual=new(x,l,h)
    assert torch.equal(actual,expected)
    probe=torch.randn_like(actual)
    (expected*probe).mean().backward();(actual*probe).mean().backward()
    for n,p in old.named_parameters():
        q=dict(new.named_parameters())[n]
        assert p.requires_grad==q.requires_grad
        # BF16 chunk accumulation can differ by last-bit rounding.
        assert torch.allclose(p.grad,q.grad,atol=2e-5 if amp else 2e-7,rtol=.02 if amp else 1e-4),n
    assert old.state_dict().keys()==new.state_dict().keys()
    for k,v in old.state_dict().items():assert torch.equal(v,new.state_dict()[k])


def test_geometry_cache_only_constants_and_no_stale_features():
    old=core('decoupled');new=fast_core(old,3,False)
    x,l,h=[torch.randn(1,16,7,9) for _ in range(3)]
    new(x,l,h)
    assert new._geometry_cache
    for row in new._geometry_cache.values():
        assert all(not t.requires_grad and t.grad_fn is None for t in row)
    changed=l+torch.randn_like(l)
    assert torch.equal(new(x,changed,h),old(x,changed,h))
    new.to('cpu')
    assert not new._geometry_cache
    for n in range(1,45):new._geometry(l,0,min(n,7))  # repeated shape keys remain bounded
    assert len(new._geometry_cache)<=32


def test_validation_diagnostics_reuse_fields_and_preserve_interventions():
    old=core('decoupled');new=fast_core(old,5,False)
    old.collect_diagnostics=new.collect_diagnostics=True
    x,l,h=[torch.randn(1,16,7,9) for _ in range(3)]
    count=[];hook=new.sampling.register_forward_hook(lambda *args:count.append(1))
    for mode in ('native','center_only','zero_coefficients','zero_offsets','no_condition',
                 'shuffle_condition','shuffle_offsets','mean_offsets','no_reparam'):
        old.audit_mode=new.audit_mode=mode
        assert torch.equal(new(x,l,h),old(x,l,h)),mode
        assert old.latest_stats.keys()==new.latest_stats.keys()
        for key,value in old.latest_stats.items():assert torch.equal(new.latest_stats[key],value),(mode,key)
    hook.remove();assert len(count)==9


def test_restore_native_and_settings_validation():
    old=core('decoupled')
    class Holder:pass
    holder=Holder()
    for i in (1,2,3):setattr(holder,f'fre{i}',SimpleNamespace(frequency_refine=copy.deepcopy(old)))
    install(holder,dict(row_chunk=0,checkpoint_levels=[]))
    assert all(isinstance(getattr(holder,f'fre{i}').frequency_refine,FastFreRefine) for i in (1,2,3))
    restore_native(holder)
    assert all(type(getattr(holder,f'fre{i}').frequency_refine) is ReparameterizedFreRefine for i in (1,2,3))
    with pytest.raises(ValueError):install(holder,dict(row_chunk=-1,checkpoint_levels=[]))
    with pytest.raises(ValueError):install(holder,dict(row_chunk=8,checkpoint_levels=[4]))


def test_complete_checkpoint_optimizer_guards():
    from experiments.coherent_band_recovery.training import identity
    cfg=dict(source_sha256='x',updates_per_epoch=384,backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5)
    saved=dict(deformable_band_reparam_recipe_sha256=identity(cfg),deformable_band_reparam_source_sha256='x',
        epoch=2,global_step=1152,optimizer_states=[dict(state={1:{}},param_groups=[
            dict(name='backbone',lr=5e-6),dict(name='retained_adapters',lr=1e-5),dict(name='new_sampling',lr=5e-5)])])
    assert inspect_checkpoint(cfg,saved)==3
    for changed in [dict(saved,global_step=1153),dict(saved,optimizer_states=[]),dict(saved,deformable_band_reparam_recipe_sha256='bad')]:
        with pytest.raises(RuntimeError):inspect_checkpoint(cfg,changed)


def test_real_cpu_optimizer_resume_matches_native_continuation(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader
    from experiments.deformable_band_reparam import train as native
    from experiments.deformable_band_reparam_fast.resume import FastExperiment
    from train_experiment import make_latest_checkpoint
    from experiments.bottleneck_afem.model import AdaIR as Source
    opts=dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source=Source(**opts).eval()
    with torch.no_grad():
        for i in (1,2,3):
            getattr(source,f'fre{i}').para1.fill_(.2)
            getattr(source,f'fre{i}').para2.fill_(.02)
    source_path=tmp_path/'source.pt';torch.save(dict(state_dict=source.state_dict()),source_path)
    cfg=dict(arm='decoupled',seed=1,init_ckpt=str(source_path),tag='smoke',epochs=1,
        backbone_lr=5e-6,retained_lr=1e-5,new_lr=5e-5,source_sha256='smoke',
        patch_size=32,train_root=str(tmp_path),lists_sha256={},code_sha256={},initial_atol=1e-6,
        intervention_crops_per_task=1,updates_per_epoch=1)
    original_model,original_source=native.AdaIR,native.Source
    monkeypatch.setattr(native,'AdaIR',lambda **kw:original_model(**opts,**kw))
    monkeypatch.setattr(native,'Source',lambda:original_source(**opts))
    current=[tmp_path/'first'];current[0].mkdir()
    monkeypatch.setattr(native,'directories',lambda cfg:(current[0],current[0]/'weights'))
    gen=torch.Generator().manual_seed(341)
    training=[(['train',1,'key'],torch.rand(3,32,32,generator=gen),torch.rand(3,32,32,generator=gen))]
    validation=[([str(t),t,str(t)],torch.rand(3,32,32,generator=gen),torch.rand(3,32,32,generator=gen)) for t in (1,3,4,5,6)]
    class Data(pl.LightningDataModule):
        def __init__(self,start):
            super().__init__();self.start_epoch=start;self.sampler=SimpleNamespace(last_iterator_epoch=start)
        def train_dataloader(self):return DataLoader(training,batch_size=1)
        def val_dataloader(self):return DataLoader(validation,batch_size=1)
    def trainer(folder,total):
        return pl.Trainer(accelerator='cpu',devices=1,max_epochs=total,logger=False,
            callbacks=[make_latest_checkpoint(folder/'weights')],enable_progress_bar=False,
            enable_model_summary=False,num_sanity_val_steps=-1 if total==1 else 0,default_root_dir=folder)
    first=native.StudyExperiment(cfg);trainer(current[0],1).fit(first,datamodule=Data(0))
    saved=current[0]/'weights/last.ckpt'
    payload=torch.load(saved,map_location='cpu',weights_only=False)
    assert inspect_checkpoint(cfg,payload)==1
    original_dir=current[0]
    results=[]
    for optimized in (False,True):
        dest=tmp_path/('fast' if optimized else 'native');shutil.copytree(original_dir,dest);current[0]=dest
        if optimized:
            descriptor=runtime_descriptor(dict(row_chunk=0,checkpoint_levels=[]))
            module=FastExperiment(cfg,descriptor,2,1)
        else:module=native.StudyExperiment(cfg)
        tr=trainer(dest,2);tr.fit(module,datamodule=Data(1),ckpt_path=str(saved),weights_only=False)
        assert tr.global_step==2
        out=torch.load(dest/'weights/last.ckpt',map_location='cpu',weights_only=False)
        assert out['epoch']==1 and out['global_step']==2
        for slot in out['optimizer_states'][0]['state'].values():assert int(slot['step'])==2
        assert out['optimizer_states'][0]['param_groups'][0]['lr']==cfg['backbone_lr']
        if optimized:
            assert out['deformable_band_reparam_fast']['runtime']==descriptor
            assert json.loads((dest/'fast_resume_transitions.json').read_text())[-1]['global_step']==1
        results.append(out)
    for key,expected in results[0]['state_dict'].items():
        actual=results[1]['state_dict'][key]
        assert torch.allclose(actual,expected,atol=2e-6,rtol=2e-5),key
    for key,a in results[0]['optimizer_states'][0]['state'].items():
        b=results[1]['optimizer_states'][0]['state'][key]
        for field in ['exp_avg','exp_avg_sq']:
            assert torch.allclose(a[field],b[field],atol=2e-8,rtol=2e-4),(key,field)
