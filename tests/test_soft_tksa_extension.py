import copy
import pytest
import torch

from experiments.soft_tksa_extension.run import extend_payload, PEAKS
from test_soft_tksa import joint_model


def checkpoint():
    cfg=dict(epochs=20,source_epoch=17,study_fingerprint='old',report_directory='old-reports')
    return dict(epoch=19,global_step=7680,
        sparse_attention_optimizer_steps=dict(attempted=7680,successful=7680),
        hyper_parameters=dict(model_variant='cart_ablation_soft_tksa_soft',max_epochs=20,
            joint_configuration=cfg,lr_schedule='constant_peak_from_step_zero',
            warmup_updates=0,lr_start_factor=1.,lr_min_factor=1.,study_fingerprint='old'),
        state_dict={'net.decoder_level1.2.attn.sparse_progress':torch.tensor(1.)},
        optimizer_states=[dict(param_groups=[dict(name=k,lr=v) for k,v in PEAKS.items()],
            state={1:{'step':torch.tensor(7680.),'exp_avg':torch.tensor(.1)}})],
        lr_schedulers=[dict(last_epoch=7680)],loops={'fit_loop':{'counter':20}},callbacks={'old':'paths'})


def test_extension_keeps_all_state_and_parent_immutable():
    old=checkpoint();new=extend_payload(old,'sha','code')
    assert new['hyper_parameters']['max_epochs']==40
    assert old['hyper_parameters']['max_epochs']==20
    for key in ['state_dict','optimizer_states','lr_schedulers','loops','sparse_attention_optimizer_steps']:
        assert new[key] is old[key]
    cfg=new['hyper_parameters']['joint_configuration']
    assert cfg['source_epoch']==17  # First resumed sampler epoch is 17+20, not17.
    assert cfg['extension']['start_epoch']==20
    assert cfg['extension']['finish_epoch']==40
    assert new['callbacks']=={}
    assert old['callbacks']=={'old':'paths'}


@pytest.mark.parametrize('change',['epoch','lr','scheduler','skips'])
def test_reject_inconsistent_sources(change):
    cp=checkpoint()
    if change=='epoch':cp['epoch']=18
    if change=='lr':cp['optimizer_states'][0]['param_groups'][0]['lr']=1e-6
    if change=='scheduler':cp['lr_schedulers'][0]['last_epoch']=0
    if change=='skips':cp['sparse_attention_optimizer_steps']['successful']-=1
    with pytest.raises(ValueError):extend_payload(cp,'sha','code')


def test_native_lightning_resume_keeps_moments_lr_and_epoch(monkeypatch,tmp_path):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback,ModelCheckpoint
    from torch.utils.data import Dataset,DataLoader,SequentialSampler
    class Samples(Dataset):
        def __init__(self):self.images=torch.rand(4,3,16,16)
        def __len__(self):return 4
        def __getitem__(self,i):return (str(i),i%7),self.images[i],self.images[i]*.9
    class Sampler(SequentialSampler):
        def __init__(self,data,epoch):super().__init__(data);self.epoch=epoch;self.observed=[]
        def set_epoch(self,epoch):self.epoch=epoch
        def __iter__(self):self.observed.append(self.epoch);return super().__iter__()
    captured=[]
    class Capture(Callback):
        def on_train_start(self,trainer,module):
            captured.append(dict(step=trainer.global_step,
                rates=[g['lr'] for g in trainer.optimizers[0].param_groups],
                moments=copy.deepcopy(trainer.optimizers[0].state_dict())))
    def trainer(epochs,folder):
        return pl.Trainer(max_epochs=epochs,accelerator='cpu',devices=1,precision='32-true',
            accumulate_grad_batches=2,logger=False,num_sanity_val_steps=0,enable_model_summary=False,
            enable_progress_bar=False,callbacks=[Capture(),ModelCheckpoint(dirpath=folder,filename='last',
                monitor=None,save_on_train_epoch_end=True,enable_version_counter=False)])
    data=Samples(); first_sampler=Sampler(data,17)
    first,_=joint_model(monkeypatch,tmp_path,True)
    trainer(1,tmp_path/'first').fit(first,train_dataloaders=DataLoader(data,batch_size=1,sampler=first_sampler))
    cp=torch.load(tmp_path/'first/last.ckpt',weights_only=False)
    cfg=copy.deepcopy(cp['hyper_parameters']['joint_configuration'])
    cfg.update(epochs=40,study_fingerprint='extension',report_directory=str(tmp_path/'extended-reports'))
    cp['hyper_parameters'].update(max_epochs=40,study_fingerprint='extension',joint_configuration=cfg)
    cp['callbacks']={}
    torch.save(cp,tmp_path/'transition.ckpt')
    resumed,_=joint_model(monkeypatch,tmp_path,False)
    resumed.hparams.update(max_epochs=40,study_fingerprint='extension',joint_configuration=cfg)
    second_sampler=Sampler(data,18)
    second=trainer(2,tmp_path/'second')
    second.fit(resumed,train_dataloaders=DataLoader(data,batch_size=1,sampler=second_sampler),
               ckpt_path=tmp_path/'transition.ckpt',weights_only=False)
    assert captured[-1]['step']==2 and second.global_step==4
    assert captured[-1]['rates']==pytest.approx(list(PEAKS.values()))
    assert set(second_sampler.observed)=={18}
    assert resumed._optimizer_attempted_steps==resumed._optimizer_successful_steps==4
    for key,state in cp['optimizer_states'][0]['state'].items():
        for name in ('step','exp_avg','exp_avg_sq'):
            torch.testing.assert_close(captured[-1]['moments']['state'][key][name],state[name],rtol=0,atol=0)
