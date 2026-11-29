import copy
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.sparse_attention.model import AdaIR as SparseAdaIR
from experiments.soft_tksa.model import AdaIR,MARKERS
from experiments.soft_tksa.train import SoftTKSAExperiment,transfer_moments
from experiments.soft_tksa.run import command
from test_sparse_attention_runner import TINY,experiment


def donor():
    torch.manual_seed(123)
    model=SparseAdaIR(**TINY,configuration='sparse_attention_tksa')
    model.set_sparse_progress(1.)
    with torch.no_grad():
        for level in (1,2,3):getattr(model,f'fre{level}').para1.fill_(.1)
        model.decoder_level1[2].attn.mixture_logits.copy_(torch.tensor([.1,.2,-.1,0.]))
    return model


@pytest.mark.parametrize('arm',['soft','control'])
def test_common_weights_and_sparse_progress_are_preserved(arm):
    old=donor(); model=AdaIR(**TINY,configuration='soft_tksa_'+arm)
    result=model.load_state_dict(old.state_dict(),strict=False)
    assert not result.unexpected_keys
    assert all(k in MARKERS or '.band_cutoff.' in k for k in result.missing_keys)
    for k,v in old.state_dict().items():torch.testing.assert_close(model.state_dict()[k],v,rtol=0,atol=0)
    assert model.get_sparse_progress()==1.
    if arm=='control':
        x=torch.rand(1,3,32,32)
        with torch.no_grad():torch.testing.assert_close(model(x),old(x),rtol=0,atol=0)
    else:
        with torch.autocast('cpu',dtype=torch.bfloat16):
            value=model(torch.rand(1,3,64,64));value.float().square().mean().backward()
        assert torch.isfinite(value).all()
        for level in (1,2,3):
            module=getattr(model,f'fre{level}')
            assert float(module.latest_frequency_stats['low_mask_fraction'])>0
            assert float(module.latest_frequency_stats['cutoff_x'])==pytest.approx(.12)
            assert module.band_cutoff[-1].weight.grad is not None
            assert torch.isfinite(module.band_cutoff[-1].weight.grad).all()


def test_strict_loading_rejects_partial_wrong_arm_and_untrained_sparse():
    source=donor().state_dict();model=AdaIR(**TINY)
    partial=copy.deepcopy(source);partial.pop('output.weight')
    with pytest.raises(RuntimeError):model.load_state_dict(partial,strict=False)
    partial=copy.deepcopy(source);partial['decoder_level1.2.attn.sparse_progress'].fill_(.5)
    with pytest.raises(RuntimeError):model.load_state_dict(partial,strict=False)
    model.load_state_dict(source,strict=False)
    control=AdaIR(**TINY,configuration='soft_tksa_control')
    with pytest.raises(RuntimeError):control.load_state_dict(model.state_dict(),strict=False)
    restored=AdaIR(**TINY);restored.load_state_dict(model.state_dict())
    assert restored.get_sparse_progress()==1.


def joint_model(monkeypatch,tmp_path,transfer=False):
    import train_experiment as shared
    old=experiment(monkeypatch)
    old.net.set_sparse_progress(1.)
    optimizer=old.configure_optimizers()['optimizer']
    monkeypatch.setattr(old,'log',lambda *a,**kw:None)
    old.net(torch.rand(1,3,24,24)).square().mean().backward()
    optimizer.step()
    old.net.set_sparse_progress(1.)
    source=dict(hyper_parameters=dict(old.hparams),state_dict=old.state_dict(),optimizer_states=[optimizer.state_dict()])
    path=tmp_path/'donor.ckpt';torch.save(source,path)
    source_weights=old.net.state_dict()
    monkeypatch.setattr(shared,'load_model_weights',lambda p:source_weights)
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(**TINY))
    kwargs={k:v for k,v in old.hparams.items() if k in inspect.signature(shared.AdaIRExperiment.__init__).parameters}
    kwargs.update(model_variant='cart_ablation_soft_tksa_soft',max_epochs=20)
    cfg=dict(source_checkpoint=str(path),source_epoch=17,report_directory=str(tmp_path/'reports'),
        study_fingerprint='recipe',source_sha256='source',training_data_sha256='data',official_sha256='weights')
    model=SoftTKSAExperiment(**kwargs,joint_configuration=cfg,transfer_optimizer=transfer)
    monkeypatch.setattr(model,'log',lambda *a,**kw:None)
    return model,source


def test_constant_peaks_and_name_based_adam_transfer(monkeypatch,tmp_path):
    model,source=joint_model(monkeypatch,tmp_path,True)
    configured=model.configure_optimizers();optimizer=configured['optimizer']
    assert [g['lr'] for g in optimizer.param_groups]==pytest.approx([5e-6,5e-5,2e-6])
    old_states=source['optimizer_states'][0]['state']
    assert len(optimizer.state)==len(old_states)
    for name,p in model.net.named_parameters():
        if '.band_cutoff.' in name:
            assert p.requires_grad and p not in optimizer.state
    for _ in range(5):optimizer.step();configured['lr_scheduler']['scheduler'].step()
    assert [g['lr'] for g in optimizer.param_groups]==pytest.approx([5e-6,5e-5,2e-6])
    assert not model.net.encoder_level1[0].attn.qkv.weight.requires_grad
    assert model.net.latent[0].attn.qkv.weight.requires_grad
    assert model.net.decoder_level1[2].attn.mixture_logits.requires_grad


def test_sanity_report_is_separate_and_five_epoch_windows(monkeypatch,tmp_path):
    model,_=joint_model(monkeypatch,tmp_path)
    monkeypatch.setattr(model,'log_dict',lambda *a,**kw:None)
    model._trainer=SimpleNamespace(sanity_checking=True,current_epoch=0)
    def values():
        model.on_validation_epoch_start()
        for key in model._validation_stats:
            model._validation_stats[key]=dict(count=1,psnr=30.1,base_psnr=30.,ssim=.9,base_ssim=.9)
    values();model.on_validation_epoch_end()
    assert (tmp_path/'reports/initial_validation.json').exists()
    assert not list((tmp_path/'reports').glob('validation-*.json'))
    for epoch in range(10):
        model._trainer=SimpleNamespace(sanity_checking=False,current_epoch=epoch)
        values();model.on_validation_epoch_end()
    assert (tmp_path/'reports/window-5.json').exists()
    assert (tmp_path/'reports/window-10.json').exists()
    assert not (tmp_path/'reports/window-6.json').exists()


def test_resume_preserves_native_optimizer_and_constant_schedule(monkeypatch,tmp_path):
    model,_=joint_model(monkeypatch,tmp_path,True)
    setup=model.configure_optimizers();optimizer=setup['optimizer'];scheduler=setup['lr_scheduler']['scheduler']
    for _ in range(3):optimizer.step();scheduler.step()
    model._optimizer_attempted_steps=3
    saved=dict(hyper_parameters=dict(model.hparams),state_dict=model.state_dict(),global_step=3)
    model.on_save_checkpoint(saved)
    resumed,_=joint_model(monkeypatch,tmp_path,False)
    resumed.load_state_dict(saved['state_dict'])
    resumed.on_load_checkpoint(saved)
    other=resumed.configure_optimizers()
    other['optimizer'].load_state_dict(optimizer.state_dict())
    other['lr_scheduler']['scheduler'].load_state_dict(scheduler.state_dict())
    assert resumed._optimizer_successful_steps==3
    assert resumed.net.get_sparse_progress()==1.
    assert [g['lr'] for g in other['optimizer'].param_groups]==pytest.approx([5e-6,5e-5,2e-6])
    wrong=copy.deepcopy(saved);wrong['hyper_parameters']['joint_configuration']['source_epoch']=18
    with pytest.raises(RuntimeError):resumed.on_load_checkpoint(wrong)


def test_queue_command_does_not_restore_old_scheduler():
    cfg=dict(arm='soft',official_checkpoint='official',source_checkpoint='trained-tksa',epochs=20,
        lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5)
    argv=command(cfg,'config.json','run')
    assert argv[argv.index('--init-backbone')+1]=='trained-tksa'
    assert '--resume' not in argv
    assert argv[argv.index('--warmup-epochs')+1]=='0'
    resumed=command(cfg,'config.json','run',resume='native.ckpt')
    assert '--init-backbone' not in resumed
    assert resumed[resumed.index('--resume')+1]=='native.ckpt'


def test_lightning_full_sanity_validation_then_real_updates(monkeypatch,tmp_path):
    import lightning.pytorch as pl
    from torch.utils.data import Dataset,DataLoader,SequentialSampler
    model,_=joint_model(monkeypatch,tmp_path,True)
    class Samples(Dataset):
        def __init__(self,count):
            self.images=torch.rand(count,3,16,16)
        def __len__(self):return len(self.images)
        def __getitem__(self,index):
            return (str(index),index%7),self.images[index],self.images[index]*.9
    class Sampler(SequentialSampler):
        def __init__(self,data):
            super().__init__(data);self.epoch=17;self.observed=[]
        def set_epoch(self,epoch):self.epoch=epoch
        def __iter__(self):
            self.observed.append(self.epoch)
            return super().__iter__()
    dataset=Samples(4);sampler=Sampler(dataset)
    trainer=pl.Trainer(max_epochs=1,accelerator='cpu',devices=1,precision='32-true',
        accumulate_grad_batches=2,num_sanity_val_steps=-1,logger=False,enable_checkpointing=False,
        enable_progress_bar=False,enable_model_summary=False)
    trainer.fit(model,train_dataloaders=DataLoader(dataset,batch_size=1,sampler=sampler),
        val_dataloaders=DataLoader(Samples(7),batch_size=1))
    assert trainer.global_step==2
    assert model._optimizer_attempted_steps==model._optimizer_successful_steps==2
    assert (tmp_path/'reports/initial_validation.json').exists()
    assert (tmp_path/'reports/validation-001.json').exists()
    assert set(sampler.observed)=={17}
    assert [g['lr'] for g in trainer.optimizers[0].param_groups]==pytest.approx([5e-6,5e-5,2e-6])
