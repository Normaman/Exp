"""Offline reconstruction training after bounded common replacement fitting."""
import argparse
import json
from pathlib import Path
import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from evaluate_experiment import clean_state_dict
from train_experiment import make_latest_checkpoint
from experiments.adaptive_kernel.train import Experiment as BaseExperiment, FullImageBest
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from experiments.multiscale_tksa.data import FiveTaskDataset, TASK_IDS
from experiments.star_encoder.validation import fp32_evaluation, tensor_metrics
from experiments.invariant_encoder.metrics import region_errors
from experiments.training_reports import window_report, render
from experiments.adair_skip_matching.validation import full_validation
from experiments.bottleneck_afem.model import AdaIR as AFEMSource
from net.model_frequency_expert_ablation import AdaIR as Official
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, protocol_digest
from .model import AdaIR, PREFIX
from .runtime import ROOT, check, load_payload, native_checkpoint, data_args, hparams, prepared_paths


def optimizer_groups(net,cfg):
    groups={k:[] for k in ('main_backbone','frequency_shared','existing_adapters','replacements')}
    for n,p in net.named_parameters():
        if not p.requires_grad:continue
        key=('replacements' if net.is_replacement_parameter(n) else 'existing_adapters' if net.is_adapter_parameter(n)
             else 'frequency_shared' if n.startswith(('fre1.','fre2.','fre3.')) else 'main_backbone')
        groups[key].append(p)
    rates=dict(main_backbone=cfg['backbone_lr'],frequency_shared=cfg['lr'],
        existing_adapters=cfg['new_module_lr'],replacements=cfg['replacement_lr'])
    return [dict(params=v,name=k,lr=rates[k]) for k,v in groups.items() if v]


class Experiment(BaseExperiment):
    def __init__(self,cfg):
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(hparams(cfg))
        self.cfg=cfg
        self.net=AdaIR(configuration=PREFIX+cfg['arm'])
        self.selection_ready=False;self.successful_updates=0;self.validated_epoch=0;self.initial_crop=None
        object.__setattr__(self,'_official',None)
        object.__setattr__(self,'_crop_source',None)

    def configure_optimizers(self):
        optimizer=torch.optim.AdamW(optimizer_groups(self.net,self.cfg),weight_decay=.01)
        optimizer.register_step_post_hook(self._record_step)
        return optimizer

    def on_train_epoch_start(self):
        self.selection_ready=False
        self.trainer.train_dataloader.sampler.set_epoch(self.cfg['source_epoch']+self.current_epoch)
        print(f'Structure-frequency {self.cfg["arm"]}: epoch{self.current_epoch+1}/{self.cfg["epochs"]}; '
            '1536 batches/384 updates; all active backbone unfrozen; original skips; sigma25; L1; constant LR.',flush=True)

    def crop_reference_path(self):
        path=Path(self.cfg['report_directory']).parent/'crop-reference.json'
        keys=('source_checkpoint_sha256','source_sha256','training_data_sha256','seed','patch_size')
        return path,protocol_digest({k:self.cfg[k] for k in keys})

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self.reference_rows=[]
        if self.trainer.sanity_checking and self.initial_crop is None:
            path,fingerprint=self.crop_reference_path()
            if path.exists():
                result=json.loads(path.read_text())
                if result.get('fingerprint')==fingerprint:self.initial_crop=result['metrics']
            if self.initial_crop is None:
                source=AFEMSource(configuration='bottleneck_afem_rfem_afem').eval().requires_grad_(False).to(self.device)
                source.load_state_dict(clean_state_dict(load_payload(self.cfg['source_checkpoint'])))
                object.__setattr__(self,'_crop_source',source)

    def validation_step(self,batch,batch_idx):
        meta,image,target=batch;task=int(meta[1][0])
        with fp32_evaluation(self.net):
            prediction=self.net(image.float()).float().clamp(0,1)
            psnr,ssim=tensor_metrics(prediction,target)
            self.rows.append(dict(task=task,psnr=psnr,ssim=ssim))
            if self._crop_source is not None:
                refpsnr,refssim=tensor_metrics(self._crop_source(image.float()),target)
                self.reference_rows.append(dict(task=task,psnr=refpsnr,ssim=refssim))
            if task in (1,3):
                for name,(total,count) in region_errors(prediction,target.float(),image.float(),task).items():
                    pair=self.regions.setdefault(TASK_NAMES[task]+'_'+name,[0.,0]);pair[0]+=total;pair[1]+=count
            if (self.trainer.sanity_checking or (self.current_epoch+1)%5 or batch_idx not in self.audit_indices):return
            modes=[]
            if self.cfg['arm'] in ('encoder','joint'):modes.append('no_axial_context')
            if self.cfg['arm'] in ('frequency','joint'):modes+=['no_spectral','mean_affine','shuffle_affine']
            try:
                for mode in modes:
                    self.net.set_chain_audit(mode)
                    changed=self.net(image.float()).float().clamp(0,1)
                    score,_=tensor_metrics(changed,target)
                    self.interventions.append(dict(task=TASK_NAMES[task],image=str(meta[0][0]),mode=mode,
                        delta_psnr=score-psnr,output_change_rms=float((changed-prediction).square().mean().sqrt())))
            finally:self.net.set_chain_audit('native')

    @staticmethod
    def summarize(rows):
        result={}
        for task in TASK_IDS:
            group=[r for r in rows if r['task']==task]
            if not group:raise RuntimeError('Missing validation task')
            result[TASK_NAMES[task]]=dict(count=len(group),psnr=sum(r['psnr'] for r in group)/len(group),
                ssim=sum(r['ssim'] for r in group)/len(group))
        return result

    def on_validation_epoch_end(self):
        root=Path(self.cfg['report_directory']);epoch=self.current_epoch+1
        summary=self.summarize(self.rows)
        if self.reference_rows:
            self.initial_crop=self.summarize(self.reference_rows)
            path,fingerprint=self.crop_reference_path()
            atomic_json(path,dict(fingerprint=fingerprint,metrics=self.initial_crop))
        object.__setattr__(self,'_crop_source',None)
        if self.initial_crop is None:raise RuntimeError('Missing AFEM crop reference')
        delta={t:r['psnr']-self.initial_crop[t]['psnr'] for t,r in summary.items()};delta['denoise']=delta['denoise_25']
        atomic_json(root/('initial_validation.json' if self.trainer.sanity_checking else f'validation-{epoch:03d}.json'),
            dict(epoch=0 if self.trainer.sanity_checking else epoch,metrics=summary,deltas=delta,
            diagnostics={k:v[0]/v[1] for k,v in self.regions.items()},protocol='Fixed192 holdout; delta vs SAME AFEM26, NOT fitted initialization or test'))
        self.log_dict({'val_psnr_'+t:r['psnr'] for t,r in summary.items()},on_epoch=True)
        print('Crop validation: '+json.dumps(summary),flush=True)
        if self.trainer.sanity_checking or epoch%self.cfg['full_validation_every']==0 or epoch==self.cfg['epochs']:
            if self._official is None:
                reference=Official(configuration='original').eval().requires_grad_(False).to(self.device)
                reference.load_state_dict(clean_state_dict(load_payload(self.cfg['official_checkpoint'])))
                object.__setattr__(self,'_official',reference)
            full=full_validation(self.net,self._official,self.cfg)
            full['epoch']=0 if self.trainer.sanity_checking else epoch
            atomic_json(root/('initial_full_validation.json' if self.trainer.sanity_checking else f'full-validation-{epoch:03d}.json'),full)
            print('Full-image validation: '+json.dumps(dict(score=full['score'],delta_vs_AFEM=full['delta_vs_source'])),flush=True)
            if self.trainer.sanity_checking:
                if min(full['delta_vs_source'].values()) < -self.cfg['init_tolerance']:
                    raise RuntimeError('Full-image initialization gate failed after small-crop fitting; formal training NOT started. Inspect initial_full_validation.json')
            else:
                self.log('val_score',full['score'],on_epoch=True);self.selection_ready=True
        if self.trainer.sanity_checking:return
        self.validated_epoch=epoch
        if epoch%5==0:
            history={int(p.stem.rsplit('-',1)[-1]):json.loads(p.read_text())['deltas'] for p in root.glob('validation-*.json')}
            event=window_report(history,epoch,start=1)
            if event:
                event['note']='相对AFEM起点；固定裁块趋势，不是测试；只报告，不自动停止或降LR。'
                atomic_json(root/f'window-{epoch:03d}.json',event);print(render(event),flush=True)
            atomic_json(root/f'interventions-{epoch:03d}.json',dict(records=self.interventions,
                note='Two fixed holdout crops/task only; inference sensitivity, not independent training ablation or clean-confidence proof'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-config',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args();cfg=json.loads(args.study_config.read_text());check(cfg)
    if not torch.cuda.is_available():raise RuntimeError('Formal real-image training requires CUDA')
    if cfg['precision']=='bf16-mixed' and not torch.cuda.is_bf16_supported():raise RuntimeError('Use FP32 with a new tag')
    directory=ROOT/'experiment_checkpoints'/cfg['run_name']
    resume,epoch=args.resume,0
    if resume is None:
        paths=([directory/'last.ckpt'] if (directory/'last.ckpt').exists() else [])+list(directory.glob('best-balanced-*.ckpt'))
        candidates=[]
        for path in paths:
            _,saved=native_checkpoint(path,cfg);candidates.append((saved,path.name=='last.ckpt',path))
        if candidates:resume=max(candidates)[2]
    if resume:
        _,epoch=native_checkpoint(resume,cfg)
        if epoch>=cfg['epochs']:print('Requested arm complete');return
    else:
        from .prepare import run
        run(cfg)
    pl.seed_everything(cfg['seed'],workers=True)
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    module=Experiment(cfg)
    if not resume:module.net.load_state_dict(clean_state_dict(load_payload(prepared_paths(cfg)[1])))
    print('Parameters: '+json.dumps(module.net.parameter_summary()),flush=True)
    train=FiveTaskDataset(data_args(cfg,'train',epoch));validation=FiveTaskDataset(data_args(cfg,'validation'))
    def loader(data,is_train):
        return DataLoader(data,batch_size=cfg['batch_size'] if is_train else 1,
            sampler=data.sampler if is_train else None,shuffle=False,drop_last=is_train,
            num_workers=cfg['num_workers'],persistent_workers=cfg['num_workers']>0,pin_memory=True,
            generator=torch.Generator().manual_seed(cfg['seed']+(0 if is_train else 1)))
    best=FullImageBest(dirpath=directory,filename='best-balanced-{epoch:03d}-{val_score:.4f}',
        monitor='val_score',mode='max',save_top_k=1,save_on_train_epoch_end=False,auto_insert_metric_name=False)
    callbacks=([BalancedCheckpointResume(best)] if resume else [])+[best,make_latest_checkpoint(directory)]
    trainer=pl.Trainer(accelerator='gpu',devices=1,max_epochs=cfg['epochs'],precision=cfg['precision'],
        accumulate_grad_batches=cfg['accumulate_grad_batches'],callbacks=callbacks,
        logger=CSVLogger(ROOT/'experiment_logs',name=cfg['run_name']),deterministic='warn',
        num_sanity_val_steps=0 if resume else -1,log_every_n_steps=50,enable_model_summary=False)
    trainer.fit(module,train_dataloaders=loader(train,True),val_dataloaders=loader(validation,False),ckpt_path=resume)
    atomic_json(directory/'training_complete.json',dict(epochs=cfg['epochs'],global_step=trainer.global_step,
        fingerprint=cfg['study_fingerprint'],best=best.best_model_path,last=str(directory/'last.ckpt')))


if __name__=='__main__':main()
