"""Offline all-task L1+FFT training; NEVER modifies/runs observed_detail jobs."""
import argparse
import json
from pathlib import Path
import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from evaluate_experiment import clean_state_dict
from train_experiment import make_latest_checkpoint
from experiments.observed_detail.train import Experiment as Bookkeeping, SourceAlignedSampler
from experiments.adaptive_kernel.train import Experiment as BaseExperiment, FullImageBest
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from experiments.multiscale_tksa.data import FiveTaskDataset
from experiments.star_encoder.validation import fp32_evaluation,tensor_metrics
from experiments.invariant_encoder.metrics import region_errors
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import AdaIR,PREFIX
from .losses import reconstruction_loss,output_gradient_ratio
from .runtime import ROOT,check,native_checkpoint,data_args,load_payload,hparams


def optimizer_groups(net,cfg):
    groups={key:[] for key in ('main_backbone','frequency_shared','existing_adapters','recovery_updates')}
    for name,p in net.named_parameters():
        if not p.requires_grad:continue
        key=('recovery_updates' if net.is_recovery_parameter(name) else
             'existing_adapters' if net.is_adapter_parameter(name) else
             'frequency_shared' if name.startswith(('fre1.','fre2.','fre3.')) else 'main_backbone')
        groups[key].append(p)
    rates=dict(main_backbone=cfg['backbone_lr'],frequency_shared=cfg['lr'],
               existing_adapters=cfg['new_module_lr'],recovery_updates=cfg['recovery_lr'])
    return [dict(params=values,name=key,lr=rates[key]) for key,values in groups.items() if values]


class Experiment(Bookkeeping):
    def __init__(self,cfg,source_state=None):
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(hparams(cfg))
        self.net=AdaIR(configuration=PREFIX+cfg['arm'],source_state=source_state,width=cfg['width'])
        self.cfg,self.selection_ready,self.successful_updates=cfg,False,0
        self.initial_crop,self.validated_epoch=None,0
        object.__setattr__(self,'_official',None)

    def configure_optimizers(self):
        optimizer=torch.optim.AdamW(optimizer_groups(self.net,self.cfg),weight_decay=.01)
        optimizer.register_step_post_hook(self._record_step)
        return optimizer

    def on_train_epoch_start(self):
        self.selection_ready=False
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)
        micro=self.cfg['samples_per_epoch']//self.cfg['batch_size']
        print(f'Structure recovery {self.cfg["arm"]}: epoch{self.current_epoch+1}/{self.cfg["epochs"]}; '
            f'{micro} batches/{micro//self.cfg["accumulate_grad_batches"]} updates; '
            f'all active weights unfrozen; all-task FFT weight={self.cfg["fft_weight"]}, reference128; constant LR.',flush=True)

    def training_step(self,batch,batch_idx):
        _,image,target=batch
        collect=self.successful_updates%100==0
        self.net.collect_recovery_diagnostics(collect)
        prediction=self.net(image)
        loss,parts=reconstruction_loss(prediction,target,self.cfg['fft_weight'],self.cfg['fft_reference_size'])
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(image))
        for key,value in parts.items():self.log('loss_'+key,value,on_step=True,on_epoch=True,batch_size=len(image))
        if collect:
            for key,value in self.net.recovery_diagnostics().items():self.log('recovery_'+key,value,on_step=True)
        if self.cfg['fft_weight'] and batch_idx%200==0:
            self.log('weighted_fft_to_pixel_output_gradient_ratio',output_gradient_ratio(
                prediction,target,self.cfg['fft_weight'],self.cfg['fft_reference_size']),on_step=True)
        return loss

    def on_before_optimizer_step(self,optimizer):
        BaseExperiment.on_before_optimizer_step(self,optimizer)
        grads=[p.grad.detach().float().square().sum() for n,p in self.net.named_parameters()
               if self.net.is_recovery_parameter(n) and p.grad is not None]
        if grads:self.log('recovery_gradient_norm',torch.stack(grads).sum().sqrt(),on_step=True)

    def validation_step(self,batch,batch_idx):
        meta,image,target=batch;task=int(meta[1][0])
        audit=(not self.trainer.sanity_checking and (self.current_epoch+1)%5==0 and batch_idx in self.audit_indices)
        self.net.collect_recovery_diagnostics(audit)
        with fp32_evaluation(self.net):
            prediction=self.net(image.float()).float().clamp(0,1)
            psnr,ssim=tensor_metrics(prediction,target)
            self.rows.append(dict(task=task,psnr=psnr,ssim=ssim))
            if task in (1,3):
                for key,(total,count) in region_errors(prediction,target.float(),image.float(),task).items():
                    pair=self.regions.setdefault(TASK_NAMES[task]+'_'+key,[0.,0]);pair[0]+=total;pair[1]+=count
            if not audit:return
            self.interventions.append(dict(task=TASK_NAMES[task],image=str(meta[0][0]),mode='update_statistics',
                **{key:float(value) for key,value in self.net.recovery_diagnostics().items()}))
            self.net.collect_recovery_diagnostics(False)
            try:
                for mode in ('bypass','no_reference','shuffle_reference','identity_filter','mean_gate','no_regeneration'):
                    self.net.set_recovery_audit(mode)
                    changed=self.net(image.float()).float().clamp(0,1)
                    score,_=tensor_metrics(changed,target)
                    self.interventions.append(dict(task=TASK_NAMES[task],image=str(meta[0][0]),mode=mode,
                        delta_psnr=score-psnr,output_change_rms=float((changed-prediction).square().mean().sqrt())))
            finally:self.net.set_recovery_audit('native')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-config',type=Path,required=True);p.add_argument('--resume',type=Path)
    args=p.parse_args();cfg=json.loads(args.study_config.read_text());check(cfg)
    if not torch.cuda.is_available():raise RuntimeError('Real-data training requires CUDA')
    if cfg['precision']=='bf16-mixed' and not torch.cuda.is_bf16_supported():raise RuntimeError('Use FP32 with new tag')
    directory=ROOT/'experiment_checkpoints'/cfg['run_name'];resume,epoch=args.resume,0
    if resume is None:
        paths=([directory/'last.ckpt'] if (directory/'last.ckpt').exists() else [])+list(directory.glob('best-balanced-*.ckpt'))
        candidates=[]
        for path in paths:
            _,saved=native_checkpoint(path,cfg);candidates.append((saved,path.name=='last.ckpt',path))
        if candidates:resume=max(candidates)[2]
    if resume:
        _,epoch=native_checkpoint(resume,cfg)
        if epoch>=cfg['epochs']:print('Requested arm complete');return
    pl.seed_everything(cfg['seed'],workers=True);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    state=None if resume else clean_state_dict(load_payload(cfg['source_checkpoint']))
    module=Experiment(cfg,source_state=state);del state
    print('Parameters: '+json.dumps(module.net.parameter_summary()),flush=True)
    training=FiveTaskDataset(data_args(cfg,'train',epoch));validation=FiveTaskDataset(data_args(cfg,'validation'))
    def loader(data,train):
        return DataLoader(data,batch_size=cfg['batch_size'] if train else 1,
            sampler=SourceAlignedSampler(data.sampler,cfg['source_epoch'],epoch) if train else None,
            shuffle=False,drop_last=train,num_workers=cfg['num_workers'],persistent_workers=cfg['num_workers']>0,
            pin_memory=True,generator=torch.Generator().manual_seed(cfg['seed']+(0 if train else 1)))
    best=FullImageBest(dirpath=directory,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
        monitor='val_score',mode='max',save_top_k=1,save_on_train_epoch_end=False,auto_insert_metric_name=False)
    callbacks=([BalancedCheckpointResume(best)] if resume else [])+[best,make_latest_checkpoint(directory)]
    trainer=pl.Trainer(accelerator='gpu',devices=1,max_epochs=cfg['epochs'],precision=cfg['precision'],
        accumulate_grad_batches=cfg['accumulate_grad_batches'],callbacks=callbacks,
        logger=CSVLogger(ROOT/'experiment_logs',name=cfg['run_name']),deterministic='warn',
        num_sanity_val_steps=0 if resume else -1,log_every_n_steps=50,enable_model_summary=False)
    trainer.fit(module,train_dataloaders=loader(training,True),val_dataloaders=loader(validation,False),ckpt_path=resume)
    atomic_json(directory/'training_complete.json',dict(epochs=cfg['epochs'],global_step=trainer.global_step,
        fingerprint=cfg['study_fingerprint'],best=best.best_model_path,last=str(directory/'last.ckpt')))


if __name__=='__main__':main()
