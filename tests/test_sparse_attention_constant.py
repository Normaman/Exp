import pytest
import torch

from experiments.sparse_attention_constant import extend_payload, ExtendedExperiment
from experiments.sparse_attention_recovery import train as recovery
from experiments.sparse_attention import train as base
from test_sparse_attention_runner import experiment


def checkpoint():
    return dict(epoch=16, global_step=17*384,
        sparse_attention_optimizer_steps=dict(attempted=17*384, successful=17*384),
        hyper_parameters=dict(max_epochs=17, study_fingerprint='parent',
            lr_recovery=dict(peak_lrs=dict(main_backbone=2e-6))),
        optimizer_states=[dict(param_groups=[dict(name='main_backbone',lr=2e-6)], state={'moment':'kept'})],
        lr_schedulers=[dict(last_epoch=17*384)], state_dict={'weight':torch.tensor(2.)},
        loops={'epoch':17}, callbacks={'old':'path'})


def test_extension_preserves_original_schedule_and_optimizer():
    source=checkpoint()
    result=extend_payload(source,'sha','impl')
    assert result['hyper_parameters']['max_epochs']==27
    assert source['hyper_parameters']['max_epochs']==17
    for key in ['state_dict','optimizer_states','lr_schedulers','loops']:
        assert result[key] is source[key]
    assert result['hyper_parameters']['lr_recovery']==source['hyper_parameters']['lr_recovery']
    assert result['callbacks']=={}


@pytest.mark.parametrize('epoch,lr',[(15,2e-6),(16,1e-6)])
def test_extension_requires_finished_source_and_full_peak(epoch,lr):
    source=checkpoint(); source['epoch']=epoch
    source['optimizer_states'][0]['param_groups'][0]['lr']=lr
    with pytest.raises(ValueError):extend_payload(source,'sha','impl')


def test_lightning_extends_budget_without_warmup_restart(tmp_path,monkeypatch):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback,ModelCheckpoint
    from torch.utils.data import DataLoader,TensorDataset
    images=torch.rand(4,3,16,16)
    loader=DataLoader(TensorDataset(torch.zeros(4),images,images*.9),batch_size=1)
    meta=dict(start_step=0,warmup_updates=1,start_factors={
        'frequency_shared':.1,'new_modules':.1,'main_backbone':.1})
    monkeypatch.setattr(base,'SparseAttentionExperiment',lambda *a,**kw:recovery.RecoveryExperiment(*a,recovery=meta,**kw))
    def model(epochs):
        return experiment(monkeypatch,max_epochs=epochs,updates_per_epoch=2,warmup_updates=1,
                          sparse_warmup_updates=0,training_precision='32-true')
    observations=[]
    class Capture(Callback):
        def on_train_start(self,trainer,module):
            observations.append((trainer.global_step,[g['lr'] for g in trainer.optimizers[0].param_groups],
                                 [float(s['step']) for s in trainer.optimizers[0].state.values()]))
    def trainer(epochs,folder):
        return pl.Trainer(max_epochs=epochs,accelerator='cpu',devices=1,precision='32-true',
            accumulate_grad_batches=2,logger=False,num_sanity_val_steps=0,enable_model_summary=False,
            enable_progress_bar=False,callbacks=[Capture(),ModelCheckpoint(dirpath=folder,filename='last',
                monitor=None,save_on_train_epoch_end=True,enable_version_counter=False)])
    first=trainer(2,tmp_path/'first');first.fit(model(2),train_dataloaders=loader)
    cp=torch.load(tmp_path/'first/last.ckpt',weights_only=False)
    extension={'test':'metadata'}
    cp['hyper_parameters'].update(max_epochs=3,constant_extension=extension)
    cp['callbacks']={}
    torch.save(cp,tmp_path/'transfer.ckpt')
    monkeypatch.setattr(base,'SparseAttentionExperiment',lambda *a,**kw:ExtendedExperiment(
        *a,recovery=meta,extension=extension,**kw))
    second=trainer(3,tmp_path/'second');second.fit(model(3),train_dataloaders=loader,
        ckpt_path=tmp_path/'transfer.ckpt',weights_only=False)
    assert observations[-1][0]==4
    assert observations[-1][1]==pytest.approx([5e-6,5e-5,2e-6])
    assert observations[-1][2]==[float(s['step']) for s in cp['optimizer_states'][0]['state'].values()]
    assert second.global_step==6
    assert [g['lr'] for g in second.optimizers[0].param_groups]==pytest.approx([5e-6,5e-5,2e-6])
