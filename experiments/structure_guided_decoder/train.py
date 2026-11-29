"""Offline five-task training. No baseline/source continuation job exists here."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from evaluate_experiment import clean_state_dict
from train_experiment import make_latest_checkpoint
from experiments.multiscale_tksa.data import FiveTaskDataset,TASK_IDS
from experiments.star_encoder.validation import fp32_evaluation,tensor_metrics
from experiments.frequency_loss.validation import full_validation
from experiments.invariant_encoder.metrics import region_errors
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from experiments.training_reports import window_report,render
from net.model_frequency_expert_ablation import AdaIR as Official
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import AdaIR,PREFIX,VERSION
from .runtime import (ROOT,validate_configuration,check_prepared,prepared_paths,
                      load_payload,native_checkpoint,data_args)


def optimizer_groups(net,cfg):
    groups = {name:[] for name in ('main_backbone','frequency_shared','new_modules')}
    for name,p in net.named_parameters():
        if not p.requires_grad:continue
        group = ('new_modules' if net.is_adapter_parameter(name) else
                 'frequency_shared' if name.startswith(('fre1.','fre2.','fre3.')) else 'main_backbone')
        groups[group].append(p)
    rates = dict(main_backbone=cfg['backbone_lr'],frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'])
    return [dict(params=values,name=name,lr=rates[name]) for name,values in groups.items() if values]


class Experiment(pl.LightningModule):
    def __init__(self,cfg):
        super().__init__()
        self.save_hyperparameters(dict(model_variant=cfg['model_variant'],study_configuration=cfg,
            structure_decoder_version=VERSION,lr_schedule='constant_group_peak',all_active_backbone_unfrozen=True))
        self.net = AdaIR(configuration=PREFIX+cfg['arm'])
        if not cfg['structure_weight']:self.net.state_heads.requires_grad_(False)
        self.cfg = cfg;self.selection_ready=False;self.successful_updates=0
        self.initial_crop=None;self.validated_epoch=0
        object.__setattr__(self,'_official',None)

    def training_step(self,batch,batch_idx):
        _,image,target = batch
        prediction,states = self.net(image,return_states=True)
        pixel = F.l1_loss(prediction.float(),target.float())
        ramp = min((self.global_step+1)/max(self.cfg['structure_warmup_updates'],1),1.)
        structural = self.net.matching_loss(states,target) if self.cfg['structure_weight'] else pixel.new_zeros(())
        loss = pixel+self.cfg['structure_weight']*ramp*structural
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no optimizer update performed')
        self.log_dict(dict(loss_pixel=pixel,loss_matching=structural,matching_ramp=ramp),
                      on_step=True,on_epoch=True,batch_size=len(image))
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(image))
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(optimizer_groups(self.net,self.cfg),weight_decay=.01)
        optimizer.register_step_post_hook(self._record_step)
        return optimizer  # Deliberately no LR decay, scheduler or plateau stop.

    def _record_step(self,optimizer,args,kwargs):self.successful_updates+=1

    def on_before_optimizer_step(self,optimizer):
        norm = torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']],
            float('inf'),error_if_nonfinite=True)
        self.log('gradient_norm',norm,on_step=True,on_epoch=False)
        for g in optimizer.param_groups:self.log('lr_'+g['name'],g['lr'],on_step=True,on_epoch=False)

    def on_train_epoch_start(self):
        self.selection_ready=False
        self.trainer.train_dataloader.sampler.set_epoch(self.cfg['source_epoch']+self.current_epoch)
        print(f'Structure-guided {self.cfg["arm"]}: epoch {self.current_epoch+1}/{self.cfg["epochs"]}; '
              '3072 draws /1536 microbatches /384 updates; all active backbone unfrozen; constant LR.',flush=True)

    def on_validation_epoch_start(self):
        self.selection_ready=False;self.rows=[];self.regions={};self.interventions=[]
        dataset = self.trainer.val_dataloaders.dataset
        self.audit_indices={i for task in (1,3) for i in [j for j,s in enumerate(dataset.sample_ids)
            if s['de_type']==task][:self.cfg['audit_per_task']]}

    def validation_step(self,batch,batch_idx):
        meta,image,target = batch;task=int(meta[1][0])
        with fp32_evaluation(self.net):
            prediction = self.net(image.float()).float().clamp(0,1)
            psnr,ssim=tensor_metrics(prediction,target)
            self.rows.append(dict(task=task,psnr=psnr,ssim=ssim))
            if task in (1,3):
                for name,(total,count) in region_errors(prediction,target.float(),image.float(),task).items():
                    key=TASK_NAMES[task]+'_'+name;pair=self.regions.setdefault(key,[0.,0]);pair[0]+=total;pair[1]+=count
            if self.trainer.sanity_checking or (self.current_epoch+1)%5 or batch_idx not in self.audit_indices:return
            try:
                for mode in ('structure_off','no_history','shuffle_history'):
                    self.net.set_structure_audit_mode(mode)
                    changed=self.net(image.float()).float().clamp(0,1)
                    score,_=tensor_metrics(changed,target)
                    self.interventions.append(dict(task=TASK_NAMES[task],image=str(meta[0][0]),mode=mode,
                        delta_psnr=score-psnr,output_change_rms=float((changed-prediction).square().mean().sqrt())))
            finally:self.net.set_structure_audit_mode('native')

    def on_validation_epoch_end(self):
        root=Path(self.cfg['report_directory']);epoch=self.current_epoch+1
        metrics={}
        for task in TASK_IDS:
            rows=[r for r in self.rows if r['task']==task]
            if not rows:raise RuntimeError('Missing validation task')
            metrics[TASK_NAMES[task]]=dict(psnr=sum(r['psnr'] for r in rows)/len(rows),
                ssim=sum(r['ssim'] for r in rows)/len(rows),count=len(rows))
        if self.trainer.sanity_checking:self.initial_crop=metrics
        if self.initial_crop is None:raise RuntimeError('Resume lacks initial crop baseline')
        deltas={t:r['psnr']-self.initial_crop[t]['psnr'] for t,r in metrics.items()};deltas['denoise']=deltas['denoise_25']
        data=dict(epoch=epoch,metrics=metrics,deltas=deltas,
            diagnostics={k:v[0]/v[1] for k,v in self.regions.items()},
            protocol='Fixed192 training-side validation crops; delta is vs post-migration initialization, NOT official/source/test')
        atomic_json(root/('initial_validation.json' if self.trainer.sanity_checking else f'validation-{epoch:03d}.json'),data)
        self.log_dict({f'val_psnr_{t}':r['psnr'] for t,r in metrics.items()},on_epoch=True)
        self.log_dict({f'val_ssim_{t}':r['ssim'] for t,r in metrics.items()},on_epoch=True)
        print('Crop validation: '+json.dumps(metrics),flush=True)
        if self.trainer.sanity_checking or epoch%self.cfg['full_validation_every']==0 or epoch==self.cfg['epochs']:
            if self._official is None:
                reference=Official(configuration='original').eval().requires_grad_(False).to(self.device)
                reference.load_state_dict(clean_state_dict(load_payload(self.cfg['official_checkpoint'])))
                object.__setattr__(self,'_official',reference)
            full=full_validation(self.net,self._official,self.cfg);full['epoch']=0 if self.trainer.sanity_checking else epoch
            atomic_json(root/('initial_full_validation.json' if self.trainer.sanity_checking else f'full-validation-{epoch:03d}.json'),full)
            if not self.trainer.sanity_checking:
                self.log('val_score',full['score'],on_epoch=True);self.selection_ready=True
            print('Full-image validation: '+json.dumps(dict(score=full['score'],delta_vs_source=full['delta_vs_source'])),flush=True)
        if not self.trainer.sanity_checking:
            self.validated_epoch=epoch
            if epoch%5==0:
                history={int(p.stem.split('-')[-1]):json.loads(p.read_text())['deltas'] for p in root.glob('validation-*.json')}
                event=window_report(history,epoch,start=1)
                if event:
                    event['note']='固定裁块，相对本组迁移后起点；不是官方差值。最优权重只由独立FP32整图验证选择。'
                    atomic_json(root/f'window-{epoch:03d}.json',event);print(render(event),flush=True)
                    with (root/'reports.log').open('a') as handle:handle.write(render(event))
                atomic_json(root/f'interventions-{epoch:03d}.json',dict(records=self.interventions,
                    note='Sensitivity only; shuffle_history mismatches history/current alignment, not a spatial-attention permutation test.'))

    def on_save_checkpoint(self,checkpoint):
        checkpoint.update(successful_updates=self.successful_updates,initial_crop=self.initial_crop,
                          validated_epoch=self.validated_epoch)

    def on_load_checkpoint(self,checkpoint):
        if checkpoint['hyper_parameters']!=dict(self.hparams):raise RuntimeError('Native training recipe changed')
        self.successful_updates=checkpoint['successful_updates'];self.initial_crop=checkpoint['initial_crop']
        self.validated_epoch=checkpoint['validated_epoch']


class FullImageBest(ModelCheckpoint):
    def on_validation_end(self,trainer,pl_module):
        if pl_module.selection_ready:super().on_validation_end(trainer,pl_module)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-config',type=Path,required=True);parser.add_argument('--resume',type=Path)
    args=parser.parse_args();cfg=json.loads(args.study_config.read_text());validate_configuration(cfg)
    if not check_prepared(cfg):raise RuntimeError('Approved migration checkpoint is required')
    if not torch.cuda.is_available():raise RuntimeError('Offline formal training requires CUDA')
    if cfg['precision']=='bf16-mixed' and not torch.cuda.is_bf16_supported():raise RuntimeError('Use --precision 32-true with a new tag')
    initial_epoch=0
    if args.resume:_,initial_epoch=native_checkpoint(args.resume,cfg)
    pl.seed_everything(cfg['seed'],workers=True);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    module=Experiment(cfg)
    if not args.resume:module.net.load_state_dict(clean_state_dict(load_payload(prepared_paths(cfg)[1])))
    print('Parameters: '+json.dumps(module.net.parameter_summary()),flush=True)
    dataset=FiveTaskDataset(data_args(cfg,'train',initial_epoch));validation=FiveTaskDataset(data_args(cfg,'validation'))
    def loader(data,training):
        return DataLoader(data,batch_size=cfg['batch_size'] if training else 1,
            sampler=data.sampler if training else None,shuffle=False,drop_last=training,
            num_workers=cfg['num_workers'],persistent_workers=cfg['num_workers']>0,pin_memory=True,
            generator=torch.Generator().manual_seed(cfg['seed']+(0 if training else 1)))
    directory=ROOT/'experiment_checkpoints'/cfg['run_name']
    best=FullImageBest(dirpath=directory,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
        monitor='val_score',mode='max',save_top_k=1,save_on_train_epoch_end=False,auto_insert_metric_name=False)
    callbacks=([BalancedCheckpointResume(best)] if args.resume else [])+[best,make_latest_checkpoint(directory)]
    trainer=pl.Trainer(accelerator='gpu',devices=1,max_epochs=cfg['epochs'],precision=cfg['precision'],
        accumulate_grad_batches=cfg['accumulate_grad_batches'],callbacks=callbacks,
        logger=CSVLogger(ROOT/'experiment_logs',name=cfg['run_name']),deterministic='warn',
        num_sanity_val_steps=0 if args.resume else -1,log_every_n_steps=50,enable_model_summary=False)
    trainer.fit(module,train_dataloaders=loader(dataset,True),val_dataloaders=loader(validation,False),ckpt_path=args.resume)


if __name__=='__main__':main()
