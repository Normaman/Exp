import copy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader,Dataset,Sampler

from experiments.reference_recovery_fast.cache import CandidateCache,cached_candidates,ORIGINAL
from experiments.reference_recovery_fast.engine import FastReferenceExperiment
from experiments.reference_recovery_fast.execution import fast_execution
from experiments.reference_recovery.operators import ReferenceAttention
from test_reference_recovery import experiment as original_experiment


def test_cached_geometry_is_identical_bounded_and_not_serialized():
    cache=CandidateCache(max_bytes=2000)
    for start in (0,4,0,8,4):
        expected=ORIGINAL(7,9,start,start+4,torch.device('cpu'))
        actual=cache(7,9,start,start+4,torch.device('cpu'))
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
        assert cache.bytes<=cache.max_bytes


def test_cache_preserves_outputs_and_backward():
    torch.manual_seed(91)
    a=ReferenceAttention(16,1,False,'contribution',chunk=17);a.set_progress(1.)
    b=copy.deepcopy(a);x=torch.rand(1,16,7,9);observation=torch.rand(1,3,7,9)
    native=a(x,observation);native.square().mean().backward()
    with fast_execution() as cache:
        fast=b(x,observation);fast.square().mean().backward()
        assert cache.hits>0
    torch.testing.assert_close(native,fast,atol=0,rtol=0)
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)


@pytest.mark.parametrize('dtype',[None,torch.bfloat16])
def test_four_microbatches_and_optimizer_update_match(tmp_path,monkeypatch,dtype):
    torch.manual_seed(29)
    original=original_experiment(tmp_path,monkeypatch)
    fast=copy.deepcopy(original);fast.__class__=FastReferenceExperiment;fast._fast_pending=None
    for model in (original,fast):
        model.log=lambda *a,**kw:None;model.log_dict=lambda *a,**kw:None
        model._optimizer_successful_steps=384;model._optimizer_attempted_steps=384
        model.net.set_reference_progress(1.)
    context=(lambda:torch.autocast('cpu',dtype=dtype)) if dtype else nullcontext
    fast._trainer=SimpleNamespace(accumulate_grad_batches=4,num_devices=1,
                                  precision_plugin=SimpleNamespace(forward_context=context))
    opts=[model.configure_optimizers()['optimizer'] for model in (original,fast)]
    batches=[]
    for ids in ([3,2],[4,6],[0,3],[1,5]):
        batches.append(((['a','b'],torch.tensor(ids)),torch.rand(2,3,32,32),torch.rand(2,3,32,32)))
    logged={};fast.log_dict=lambda values,**kw:logged.update(values)
    for opt in opts:opt.zero_grad(set_to_none=True)
    for batch in batches:
        with context():loss=original.training_step(batch,0)
        (loss/4).backward()
        with context():loss=fast.training_step(batch,0)
        fast.on_before_backward(loss/4);(loss/4).backward();fast.on_after_backward()
        assert fast._fast_pending is None
        assert float(logged['train_aux_to_reconstruction'])<=.10001
    a_grads=[];d_grads=[]
    for (name,a),(_,b) in zip(original.net.named_parameters(),fast.net.named_parameters()):
        if a.grad is not None:
            assert b.grad is not None,name
            a_grads.append(a.grad.flatten());d_grads.append((a.grad-b.grad).flatten())
    relative=torch.cat(d_grads).norm()/torch.cat(a_grads).norm()
    assert relative<(2e-4 if dtype is None else 5e-3),float(relative)
    for opt in opts:opt.step()
    difference=max(float((p-q).abs().max()) for p,q in zip(original.net.parameters(),fast.net.parameters()))
    assert difference<(2e-6 if dtype is None else 2e-5),difference


def test_gradient_snapshot_happens_after_zero_grad(tmp_path,monkeypatch):
    original=original_experiment(tmp_path,monkeypatch)
    original.log=lambda *a,**kw:None;original.log_dict=lambda *a,**kw:None
    original.__class__=FastReferenceExperiment;original._fast_pending=None
    original.net.set_reference_progress(1.)
    params=original.net.routing_parameters()
    for p in params:p.grad=torch.full_like(p,123.)
    batch=((['a'],torch.tensor([3])),torch.rand(1,3,32,32),torch.rand(1,3,32,32))
    loss=original.training_step(batch,0)
    # Lightning clears stale gradients after training_step on the first microbatch.
    for p in original.parameters():p.grad=None
    original.on_before_backward(loss/4)
    assert all(g is None for g in original._fast_pending['previous_grads'])
    (loss/4).backward();original.on_after_backward()


def test_lightning_accumulation_and_epoch_boundary_resume(tmp_path,monkeypatch):
    class Images(Dataset):
        def __init__(self):
            generator=torch.Generator().manual_seed(67)
            self.x=torch.rand(8,3,32,32,generator=generator)
            self.y=torch.rand(8,3,32,32,generator=generator)
        def __len__(self):return 8
        def __getitem__(self,i):return (str(i),[3,2,4,6,0,3,1,5][i]),self.x[i],self.y[i]
    class EpochSampler(Sampler):
        def __init__(self):self.epochs=[]
        def set_epoch(self,epoch):self.epochs.append(epoch)
        def __iter__(self):return iter(range(8))
        def __len__(self):return 8
    torch.manual_seed(45)
    base=original_experiment(tmp_path,monkeypatch)
    base.__class__=FastReferenceExperiment;base._fast_pending=None
    # Exercise logging from actual Lightning backward hooks, not mocked hooks.
    uninterrupted=copy.deepcopy(base);first=copy.deepcopy(base)
    def trainer(epochs):
        return pl.Trainer(accelerator='cpu',devices=1,precision='32-true',max_epochs=epochs,
            accumulate_grad_batches=4,logger=False,enable_checkpointing=False,
            enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=0)
    def loader():
        sampler=EpochSampler();return DataLoader(Images(),batch_size=2,sampler=sampler),sampler
    data,_=loader();t=trainer(2)
    with fast_execution():t.fit(uninterrupted,train_dataloaders=data)
    data,_=loader();t=trainer(1)
    with fast_execution():t.fit(first,train_dataloaders=data)
    path=tmp_path/'epoch1.ckpt';t.save_checkpoint(path)
    resumed=copy.deepcopy(base);data,sampler=loader();t=trainer(2)
    with fast_execution():t.fit(resumed,train_dataloaders=data,ckpt_path=path,weights_only=False)
    assert sampler.epochs and set(sampler.epochs)=={1}
    assert resumed._optimizer_successful_steps==uninterrupted._optimizer_successful_steps==2
    for p,q in zip(resumed.net.parameters(),uninterrupted.net.parameters()):
        torch.testing.assert_close(p,q,atol=0,rtol=0)
    from experiments.reference_recovery_fast.run import equal_tree
    assert equal_tree(resumed.trainer.optimizers[0].state_dict(),uninterrupted.trainer.optimizers[0].state_dict())


def test_transition_preserves_native_training_state_and_rebases_only_metadata():
    from experiments.reference_recovery_fast.run import transition_payload,PEAKS,DIRECTORY
    from experiments.reference_recovery_fast.runtime import execution_digest
    from utils.evaluation_progress import protocol_digest
    cfg=dict(arm='contribution',epochs=40,precision='bf16-mixed',report_directory='/old/reports',run_name='old')
    cfg['study_fingerprint']=protocol_digest(cfg)
    source=dict(hyper_parameters=dict(model_variant='cart_ablation_reference_recovery_contribution',
        max_epochs=40,study_configuration=cfg,study_fingerprint=cfg['study_fingerprint']),
        epoch=19,global_step=7680,context_spatial_optimizer_steps=dict(attempted=7680,successful=7680),
        state_dict={'net.decoder_level1.2.attn.mix_progress':torch.tensor(1.),'net.weight':torch.randn(4)},
        optimizer_states=[dict(state={0:dict(exp_avg=torch.randn(4),exp_avg_sq=torch.rand(4))},
            param_groups=[dict(name=k,lr=v,params=[i]) for i,(k,v) in enumerate(PEAKS.items())])],
        lr_schedulers=[dict(last_epoch=7680)],loops={'sentinel':[20,7680]},
        callbacks={'balanced':dict(monitor='val_score',best_model_path='/old/best-balanced-016.ckpt',
            dirpath='/old',best_k_models={'/old/best-balanced-016.ckpt':torch.tensor(.1)},
            kth_best_model_path='/old/best-balanced-016.ckpt',last_model_path='')})
    result=transition_payload(source,'source-sha',dict(passed=True,source_sha256='source-sha',execution_sha256=execution_digest()))
    for field in ('state_dict','optimizer_states','lr_schedulers','loops'):
        assert result[field] is source[field]
    assert result['hyper_parameters']['study_configuration']['report_directory']!=cfg['report_directory']
    assert result['callbacks']['balanced']['dirpath']==str(DIRECTORY)
    assert source['callbacks']['balanced']['dirpath']=='/old'


def test_balanced_best_resume_with_copied_original_header(tmp_path):
    from lightning.pytorch.callbacks import ModelCheckpoint
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    from experiments.reference_recovery_fast.run import equal_tree
    from train_experiment import make_latest_checkpoint

    class Tiny(pl.LightningModule):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.tensor(1.))
        def training_step(self,batch,batch_idx):return (self.weight-batch).square().mean()
        def validation_step(self,batch,batch_idx):
            self.log('val_score',float(self.current_epoch+1),on_epoch=True)
        def configure_optimizers(self):return torch.optim.Adam(self.parameters(),lr=.01)

    old=tmp_path/'original';new=tmp_path/'fast';new.mkdir()
    data=DataLoader(torch.ones(2),batch_size=1)
    def best(directory):
        return ModelCheckpoint(dirpath=directory,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,auto_insert_metric_name=False,
            save_on_train_epoch_end=False)
    def trainer(epochs,callbacks):
        return pl.Trainer(accelerator='cpu',devices=1,max_epochs=epochs,callbacks=callbacks,
            logger=False,enable_progress_bar=False,enable_model_summary=False,num_sanity_val_steps=0)

    previous=best(old);first=trainer(1,[previous,make_latest_checkpoint(old)])
    first.fit(Tiny(),train_dataloaders=data,val_dataloaders=data)
    original_last=(old/'last.ckpt').read_bytes()
    original_best=Path(previous.best_model_path)
    best_bytes=original_best.read_bytes();copied=new/original_best.name;copied.write_bytes(best_bytes)
    payload=torch.load(old/'last.ckpt',weights_only=False)
    state=copy.deepcopy(payload['callbacks'][previous.state_key]);state['dirpath']=str(new)
    for field in ('best_model_path','kth_best_model_path'):state[field]=str(copied)
    state['best_k_models']={str(copied):state['best_model_score']}
    payload['callbacks']={previous.state_key:state}
    transition=new/'transition.ckpt';torch.save(payload,transition)

    current=best(new)
    second=trainer(2,[BalancedCheckpointResume(current),current,make_latest_checkpoint(new)])
    second.fit(Tiny(),train_dataloaders=data,val_dataloaders=data,ckpt_path=transition,weights_only=False)
    assert float(current.best_model_score)==2.
    assert Path(current.best_model_path).name=='best-balanced-001-2.0000.ckpt'
    assert not copied.exists()  # only the rebased copy may be retired
    assert original_best.read_bytes()==best_bytes
    assert (old/'last.ckpt').read_bytes()==original_last
    resumed=torch.load(new/'last.ckpt',weights_only=False)
    assert resumed['epoch']==1 and resumed['global_step']==4
    assert equal_tree(resumed['callbacks'][current.state_key],current.state_dict())
