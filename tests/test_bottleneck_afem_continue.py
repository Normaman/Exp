import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader, TensorDataset

from experiments.bottleneck_afem_continue import runtime as rt
from experiments.bottleneck_afem_continue.run import parser, training_command


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(73); torch.set_num_threads(2)


def old_recipe():
    return dict(model_variant='cart_ablation_bottleneck_afem_rfem_afem', epochs=40,
                samples_per_epoch=8, batch_size=2, accumulate_grad_batches=2,
                backbone_lr=2e-6, lr=5e-6, new_module_lr=5e-5)


def new_recipe(old):
    return dict(old, epochs=3, backbone_lr=5e-6, lr=1e-5,
                parent_configuration=old, continuation_start_epoch=1, continuation_start_step=2,
                additional_epochs=2, parent_learning_rates=rt.rates(old), parent_checkpoint_sha256='synthetic-parent')


def snapshot():
    old = old_recipe()
    progress = lambda n: dict(current=dict(ready=n, started=n, processed=n, completed=n), is_last_batch=True)
    payload = dict(epoch=0, global_step=2, validated_epoch=1, successful_updates=2,
        initial_crop={t:dict(count=1) for t in ('denoise_25', 'derain', 'dehaze', 'deblur', 'enhance')},
        hyper_parameters=dict(study_configuration=old, bottleneck_afem_version=1),
        state_dict={'net.weight':torch.tensor([1.])},
        optimizer_states=[dict(state={0:dict(step=torch.tensor(2.), exp_avg=torch.tensor([.1]), exp_avg_sq=torch.tensor([.02]))},
            param_groups=[dict(name=k, lr=v, params=[i], weight_decay=.01) for i,(k,v) in enumerate(rt.rates(old).items())])],
        lr_schedulers=[], callbacks={'old-best':{'best_model_path':'/do-not-touch/original-best.ckpt'}},
        loops=dict(fit_loop={
            'epoch_loop.batch_progress':progress(4), 'epoch_loop.val_loop.batch_progress':progress(5),
            'epoch_progress':{k:dict(ready=1, started=1, processed=1, completed=0) for k in ('current','total')}}))
    return old, payload


def test_cli_defaults_and_no_other_arm_or_reset_optimizer():
    args = parser().parse_args([])
    assert args.additional_epochs == 10
    assert (args.backbone_lr, args.lr, args.new_module_lr) == (5e-6, 1e-5, 5e-5)
    assert not hasattr(args, 'arms') and not hasattr(args, 'fit_checkpoint')
    assert training_command('/tmp/config', '/tmp/transition')[-2:] == ['--resume','/tmp/transition']


def test_transition_only_changes_lrs_hparams_and_callback_paths():
    old, saved = snapshot(); cfg = new_recipe(old)
    before = copy.deepcopy(saved)
    changed = rt.transition_payload(saved, cfg)
    assert changed['state_dict'] is saved['state_dict']
    assert changed['optimizer_states'][0]['state'] is saved['optimizer_states'][0]['state']
    assert changed['loops'] is saved['loops']
    assert changed['global_step'] == saved['global_step'] == 2
    assert changed['hyper_parameters'] == rt.hparams(cfg)
    assert not changed['callbacks'] and saved['callbacks'] == before['callbacks']
    assert {g['name']:g['lr'] for g in changed['optimizer_states'][0]['param_groups']} == rt.rates(cfg)
    assert {g['name']:g['lr'] for g in saved['optimizer_states'][0]['param_groups']} == rt.rates(old)
    assert changed['optimizer_states'][0]['state'][0]['step'] == 2
    torch.testing.assert_close(changed['optimizer_states'][0]['state'][0]['exp_avg'], before['optimizer_states'][0]['state'][0]['exp_avg'], atol=0, rtol=0)


@pytest.mark.parametrize('broken', ['steps','validation','lr','scheduler','loop'])
def test_incomplete_or_wrong_source_rejected(broken):
    old, saved = snapshot()
    if broken == 'steps': saved['successful_updates'] -= 1
    elif broken == 'validation': saved['validated_epoch'] = 0
    elif broken == 'lr': saved['optimizer_states'][0]['param_groups'][0]['lr'] = .1
    elif broken == 'scheduler': saved['lr_schedulers'] = [dict(last_epoch=2)]
    else: saved['loops']['fit_loop']['epoch_loop.batch_progress']['current']['completed'] -= 1
    with pytest.raises(RuntimeError):
        rt.transition_payload(saved, new_recipe(old))


def test_native_transition_is_not_an_old_checkpoint(tmp_path):
    old, saved = snapshot(); cfg = new_recipe(old)
    path = tmp_path/'transition.ckpt'; torch.save(saved, path)
    with pytest.raises(RuntimeError, match='native high-LR'):
        rt.native_checkpoint(path, cfg)
    torch.save(rt.transition_payload(saved, cfg), path)
    assert rt.native_checkpoint(path, cfg)[1] == 1


def test_real_experiment_hparams_and_additional_epoch_calendar(monkeypatch):
    from experiments.bottleneck_afem import train as parent
    from experiments.bottleneck_afem.model import AdaIR
    from experiments.bottleneck_afem_continue.train import Experiment
    small = dict(dim=8, num_blocks=[3,2,2,1], num_refinement_blocks=1, heads=[1,2,4,8])
    monkeypatch.setattr(parent, 'AdaIR', lambda configuration, source_state=None:AdaIR(configuration=configuration, **small))
    cfg = dict(new_recipe(old_recipe()), arm='rfem_afem', continuation_start_epoch=16,
               epochs=26, full_validation_every=5)
    module = Experiment(cfg)
    assert dict(module.hparams) == rt.hparams(cfg)
    assert dict(module.hparams_initial) == rt.hparams(cfg)
    for current, phase, due in [(16,1,False),(19,4,False),(20,5,True),(24,9,False),(25,10,True)]:
        module._trainer = SimpleNamespace(current_epoch=current)
        assert module.phase_epoch() == phase and module.full_due() == due
    assert len(module.net.latent) == 1 and hasattr(module.net.fre1, 'frequency_refine')


def test_lightning_native_adam_moments_lrs_and_epoch_counters_preserved(tmp_path):
    # Synthetic scalar CPU optimization only; never runs actual project training.
    from train_experiment import make_latest_checkpoint
    from experiments.bottleneck_afem.train import FullImageBest
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    class Tiny(pl.LightningModule):
        def __init__(self, cfg, continued=False):
            super().__init__(); self.cfg=cfg; self.continued=continued
            self.save_hyperparameters(rt.hparams(cfg) if continued else dict(study_configuration=cfg,bottleneck_afem_version=1))
            self.a=torch.nn.Parameter(torch.tensor(.8)); self.b=torch.nn.Parameter(torch.tensor(.7)); self.c=torch.nn.Parameter(torch.tensor(.6))
            self.successful_updates=0; self.validated_epoch=0; self.selection_ready=False; self.seen=[]
            self.initial_crop={t:dict(count=1) for t in ('denoise_25','derain','dehaze','deblur','enhance')}
        def configure_optimizers(self):
            groups=[dict(params=[p],name=name,lr=rate) for p,(name,rate) in zip((self.a,self.b,self.c),rt.rates(self.cfg).items())]
            optimizer=torch.optim.AdamW(groups,weight_decay=.01)
            optimizer.register_step_post_hook(lambda *args:setattr(self,'successful_updates',self.successful_updates+1))
            return optimizer
        def training_step(self,batch,index):
            self.seen.append(self.current_epoch)
            return ((self.a+self.b*self.c-batch[0])**2).mean()
        def validation_step(self,batch,index):
            self.log('val_score',float(self.current_epoch+1),on_epoch=True)
        def on_validation_epoch_end(self):
            self.validated_epoch=self.current_epoch+1; self.selection_ready=True
        def on_train_start(self):
            self.loaded_rates={g['name']:g['lr'] for g in self.trainer.optimizers[0].param_groups}
            self.loaded_steps=[float(s['step']) for s in self.trainer.optimizers[0].state.values()]
        def on_save_checkpoint(self,payload):
            payload.update(successful_updates=self.successful_updates,validated_epoch=self.validated_epoch,initial_crop=self.initial_crop)
            if self.continued:
                payload['lr_transition']=dict(source_sha256=self.cfg['parent_checkpoint_sha256'],new_rates=rt.rates(self.cfg))
        def on_load_checkpoint(self,payload):
            assert payload['hyper_parameters']==dict(self.hparams)
            self.successful_updates=payload['successful_updates']; self.validated_epoch=payload['validated_epoch']
    old=old_recipe(); train=DataLoader(TensorDataset(torch.arange(8).float()/10),batch_size=2)
    val=DataLoader(TensorDataset(torch.ones(5)),batch_size=1)
    folder=tmp_path/'original'
    first=pl.Trainer(accelerator='cpu',devices=1,max_epochs=1,accumulate_grad_batches=2,
        callbacks=[make_latest_checkpoint(folder)],logger=False,enable_progress_bar=False,enable_model_summary=False,num_sanity_val_steps=0)
    first.fit(Tiny(old),train_dataloaders=train,val_dataloaders=val)
    original=(folder/'last.ckpt').read_bytes()
    saved=torch.load(folder/'last.ckpt',weights_only=False)
    assert rt.check_complete(saved,old)==1
    cfg=new_recipe(old); newfolder=tmp_path/'continued'; newfolder.mkdir()
    path=newfolder/'transition.ckpt'; torch.save(rt.transition_payload(saved,cfg),path)
    best=FullImageBest(dirpath=newfolder,monitor='val_score',mode='max',save_top_k=1,
        filename='best-balanced-{epoch:03d}-{val_score:.4f}',auto_insert_metric_name=False,save_on_train_epoch_end=False)
    second=pl.Trainer(accelerator='cpu',devices=1,max_epochs=3,accumulate_grad_batches=2,
        callbacks=[BalancedCheckpointResume(best),best,make_latest_checkpoint(newfolder)],
        logger=False,enable_progress_bar=False,enable_model_summary=False,num_sanity_val_steps=0)
    module=Tiny(cfg,continued=True)
    second.fit(module,train_dataloaders=train,val_dataloaders=val,ckpt_path=path,weights_only=False)
    assert module.loaded_rates==rt.rates(cfg) and module.loaded_steps==[2.,2.,2.]
    assert set(module.seen)=={1,2} and second.global_step==6
    assert all(float(s['step'])==6 for s in second.optimizers[0].state.values())
    assert (folder/'last.ckpt').read_bytes()==original
    assert rt.native_checkpoint(newfolder/'last.ckpt',cfg)[1]==3


def test_actual_experiment_hooks_resume_on_synthetic_cpu_images(tmp_path,monkeypatch):
    import json
    from torch.utils.data import Dataset, SequentialSampler
    from experiments.bottleneck_afem import train as oldtrain
    from experiments.bottleneck_afem.model import AdaIR
    from experiments.star_encoder_transfer.model import AdaIR as Source
    from experiments.bottleneck_afem_continue import train as continuation
    from train_experiment import make_latest_checkpoint
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    small=dict(dim=8,num_blocks=[3,2,2,1],num_refinement_blocks=1,heads=[1,2,4,8])
    monkeypatch.setattr(oldtrain,'AdaIR',lambda configuration,source_state=None:AdaIR(configuration=configuration,**small))
    factory=lambda configuration:Source(configuration='star_encoder_transfer_l2_joint',**small)
    monkeypatch.setattr(oldtrain,'Official',factory); monkeypatch.setattr(continuation,'Official',factory)
    tasknames=('denoise_25','derain','dehaze','deblur','enhance')
    def full(*args):
        metrics={t:dict(psnr=30.,ssim=.9,count=1) for t in tasknames}
        return dict(score=.1,metrics=dict(current=metrics),delta_vs_source={t:0. for t in tasknames})
    monkeypatch.setattr(oldtrain,'full_validation',full); monkeypatch.setattr(continuation,'full_validation',full)
    class Images(Dataset):
        sample_ids=[dict(de_type=t) for t in (1,3,4,5,6)]
        def __len__(self):return 5
        def __getitem__(self,i):
            image=torch.full((3,32,32),.1+.1*i)
            return (str(i),self.sample_ids[i]['de_type']),image,image*.9
    class Sampler(SequentialSampler):
        def set_epoch(self,epoch):self.epoch=epoch
        def __len__(self):return 8
        def __iter__(self):return iter(i%5 for i in range(8))
    source=tmp_path/'source.ckpt'; torch.save(factory(None).state_dict(),source)
    original=tmp_path/'original'; original.mkdir()
    old=dict(old_recipe(),arm='rfem_afem',source_epoch=0,report_directory=str(original),
             audit_per_task=1,full_validation_every=5,official_checkpoint=str(source))
    data=Images(); training=DataLoader(data,batch_size=2,sampler=Sampler(data)); validation=DataLoader(data,batch_size=1)
    first=pl.Trainer(accelerator='cpu',devices=1,max_epochs=1,accumulate_grad_batches=2,
        callbacks=[make_latest_checkpoint(original)],logger=False,enable_progress_bar=False,enable_model_summary=False,num_sanity_val_steps=-1)
    first.fit(oldtrain.Experiment(old),train_dataloaders=training,val_dataloaders=validation)
    saved=torch.load(original/'last.ckpt',weights_only=False)
    root=tmp_path/'continued'; root.mkdir()
    cfg=dict(new_recipe(old),report_directory=str(root),
             continuation_initial_crop=json.loads((original/'validation-001.json').read_text())['metrics'])
    transition=root/'transition.ckpt'; torch.save(rt.transition_payload(saved,cfg),transition)
    best=oldtrain.FullImageBest(dirpath=root,monitor='val_score',mode='max',save_top_k=1,
        filename='best-balanced-{epoch:03d}-{val_score:.4f}',auto_insert_metric_name=False,save_on_train_epoch_end=False)
    trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=3,accumulate_grad_batches=2,
        callbacks=[BalancedCheckpointResume(best),best,make_latest_checkpoint(root)],
        logger=False,enable_progress_bar=False,enable_model_summary=False,num_sanity_val_steps=0)
    module=continuation.Experiment(cfg)
    trainer.fit(module,train_dataloaders=training,val_dataloaders=validation,ckpt_path=transition,weights_only=False)
    assert trainer.global_step==6 and rt.native_checkpoint(root/'last.ckpt',cfg)[1]==3
    initial=json.loads((root/'continuation_initial_full_validation.json').read_text())
    assert initial['epoch']==1 and initial['continuation_epoch']==0
    final=json.loads((root/'full-validation-003.json').read_text())
    assert final['continuation_epoch']==2 and set(final['delta_vs_continuation_start'])==set(tasknames)
    assert (root/'validation-002.json').is_file() and (root/'validation-003.json').is_file()
    assert not (root/'validation-001.json').exists()
