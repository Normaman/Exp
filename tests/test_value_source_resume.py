import copy
from pathlib import Path

import pytest
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import Dataset, DataLoader, Sampler

from experiments import value_source_resume as resume
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from train_experiment import make_latest_checkpoint


def snapshot(epoch, directory):
    best = str((directory/f'best-balanced-{epoch:03d}-0.1000.ckpt').resolve())
    cfg = dict(epochs=40, lr=5e-6, new_module_lr=5e-5, backbone_lr=2e-6)
    current = lambda n: dict(ready=n, started=n, processed=n, completed=n)
    step = (epoch+1)*384
    payload = dict(epoch=epoch, global_step=step,
        hyper_parameters=dict(study_configuration=cfg, value_source_version=1),
        context_spatial_optimizer_steps=dict(attempted=step,successful=step),
        state_dict={'weight':torch.tensor([epoch+1.])},
        optimizer_states=[dict(state={0:dict(exp_avg=torch.tensor([.1]))},param_groups=[
            dict(name='frequency_shared',lr=5e-6),dict(name='new_modules',lr=5e-5),dict(name='main_backbone',lr=2e-6)])],
        lr_schedulers=[dict(last_epoch=step)],
        loops={'fit_loop':dict(epoch_progress={k:dict(ready=epoch+1,started=epoch+1,processed=epoch,completed=epoch) for k in ('current','total')},
            **{'epoch_loop.batch_progress':dict(current=current(1536),is_last_batch=True),
               'epoch_loop.val_loop.batch_progress':dict(current=current(570),is_last_batch=True)})},
        callbacks={'best':dict(monitor='val_score',best_model_path=best,best_k_models={best:torch.tensor(.1)},best_model_score=torch.tensor(.1))})
    return cfg, payload, Path(best)


def test_selects_newer_complete_best_without_touching_either_file(tmp_path):
    cfg, old, _ = snapshot(0,tmp_path)
    _, new, best = snapshot(1,tmp_path)
    torch.save(old,tmp_path/'last.ckpt');torch.save(new,best)
    before = {p:p.read_bytes() for p in (tmp_path/'last.ckpt',best)}
    chosen,complete,details = resume.select_checkpoint(cfg,tmp_path)
    assert chosen == best and not complete and details['resume_next_epoch'] == 3
    assert all(p.read_bytes() == data for p,data in before.items())
    # Once last catches up it remains the preferred resume source.
    torch.save(new,tmp_path/'last.ckpt')
    assert resume.select_checkpoint(cfg,tmp_path)[0] == tmp_path/'last.ckpt'


@pytest.mark.parametrize('broken', ['step','validation','schedule','configuration','best_path'])
def test_rejects_incomplete_or_incompatible_newer_snapshots(tmp_path,broken):
    cfg,old,_ = snapshot(0,tmp_path)
    _,new,best = snapshot(1,tmp_path)
    if broken == 'step':new['global_step'] -= 1
    elif broken == 'validation':new['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current']['completed'] -= 1
    elif broken == 'schedule':new['lr_schedulers'][0]['last_epoch'] -= 1
    elif broken == 'configuration':new['hyper_parameters']['study_configuration']['lr'] = .1
    else:new['callbacks']['best']['best_model_path'] = str(tmp_path/'missing.ckpt')
    torch.save(old,tmp_path/'last.ckpt');torch.save(new,best)
    with pytest.raises(RuntimeError):resume.select_checkpoint(cfg,tmp_path)


@pytest.mark.parametrize('workers',[0,2])
def test_native_best_resume_after_interrupt_skips_old_epoch_and_preserves_adam(tmp_path,workers):
    class Images(Dataset):
        def __len__(self):return 8
        def __getitem__(self,key):
            epoch,index = key
            return torch.tensor((index+1+epoch)/10),epoch
    class EpochSampler(Sampler):
        def __init__(self,epoch=0):self.epoch=epoch
        def set_epoch(self,epoch):self.epoch=epoch
        def __len__(self):return 8
        def __iter__(self):return iter((self.epoch,i) for i in range(8))
    class Tiny(pl.LightningModule):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.tensor(1.));self.seen=[]
        def training_step(self,batch,index):
            x,epoch=batch
            self.seen.extend((self.current_epoch,int(e)) for e in epoch)
            return (self.weight-x).square().mean()
        def validation_step(self,batch,index):self.log('val_score',float(self.current_epoch+1),on_epoch=True)
        def configure_optimizers(self):return torch.optim.Adam(self.parameters(),lr=.01)
    def trainer(directory,crash=False,restarting=False):
        best=ModelCheckpoint(dirpath=directory,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
            monitor='val_score',mode='max',save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=False)
        if crash:
            previous=best.on_validation_end
            def interrupted(trainer,model):
                previous(trainer,model)
                if trainer.current_epoch==1:raise RuntimeError('interrupt after best before last')
            best.on_validation_end=interrupted
        callbacks=([BalancedCheckpointResume(best)] if restarting else [])+[best,make_latest_checkpoint(directory)]
        return pl.Trainer(accelerator='cpu',devices=1,max_epochs=3,accumulate_grad_batches=4,
            logger=False,enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=0,callbacks=callbacks)
    def loader(epoch=0):
        return DataLoader(Images(),batch_size=2,sampler=EpochSampler(epoch),num_workers=workers,persistent_workers=workers>0)
    val=DataLoader(torch.ones(2),batch_size=1)
    uninterrupted=Tiny();a=trainer(tmp_path/'continuous')
    a.fit(uninterrupted,train_dataloaders=loader(),val_dataloaders=val)
    interrupted=Tiny();b=trainer(tmp_path/'split',crash=True)
    with pytest.raises(RuntimeError,match='interrupt after best'):
        b.fit(interrupted,train_dataloaders=loader(),val_dataloaders=val)
    best=next((tmp_path/'split').glob('best-balanced-*.ckpt'))
    assert torch.load(tmp_path/'split/last.ckpt',weights_only=False)['global_step']==1
    assert torch.load(best,weights_only=False)['global_step']==2
    restored=Tiny();c=trainer(tmp_path/'split',restarting=True)
    c.fit(restored,train_dataloaders=loader(2),val_dataloaders=val,ckpt_path=best,weights_only=False)
    assert restored.seen and all(epoch==draw_epoch==2 for epoch,draw_epoch in restored.seen)
    assert c.global_step==a.global_step==3
    torch.testing.assert_close(uninterrupted.weight,restored.weight,atol=0,rtol=0)
    from experiments.reference_recovery_fast.run import equal_tree
    assert equal_tree(a.optimizers[0].state_dict(),c.optimizers[0].state_dict())
