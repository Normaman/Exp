"""Offline training entry; original masks, constant LRs, no test-set supervision."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.context_spatial.train import ContextSpatialExperiment, resume_epoch
from experiments.official_msfn.data import EpochDataset
from experiments.training_reports import window_report,render
from train_experiment import batch_ssim
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,protocol_digest,file_digest
from .operators import relation_loss
from .runtime import register,source_digest,training_data_digest,VARIANTS


def region_errors(prediction,target,degraded):
    """Per-image diagnostics; not losses and never used for model selection."""
    gy,gx=torch.gradient(target.mean(1),dim=(-2,-1))
    energy=(gy.square()+gx.square()).sqrt()
    quantile=torch.quantile(energy.flatten(1),torch.tensor([.25,.75],device=energy.device),dim=1)
    flat=energy<=quantile[0,:,None,None]
    edges=energy>quantile[1,:,None,None]
    weak=(energy>quantile[0,:,None,None])&~edges
    near=(degraded-target).abs().amax(1)<=2/255.
    # All pixels in the 3x3 neighbourhood must satisfy the near-clean proxy.
    near=F.avg_pool2d(near[:,None].float(),3,1,1)[:,0]>=1.
    affected=(degraded-target).abs().amax(1)>4/255.
    error=(prediction-target).square().mean(1)
    result={}
    for name,mask in [('flat_mse',flat),('edge_mse',edges),('weak_texture_mse',weak),
                      ('near_clean_structure_mse',near&edges),('rain_affected_mse',affected)]:
        count=mask.flatten(1).sum(1)
        result[name]=((error*mask).flatten(1).sum(1)/count.clamp_min(1),count>0)
    return result


class StructureExperiment(ContextSpatialExperiment):
    def __init__(self,*args,study_configuration,**kwargs):
        super().__init__(*args,**kwargs)
        cfg=study_configuration
        self.save_hyperparameters(dict(study_configuration=cfg,
            selection_rule='five_family_mean_delta_psnr_without_gates',
            lr_schedule='constant_peak',structure_matching_version=1,
            loss='final_L1_plus_train_only_relation_KL' if cfg['arm']=='supervised' else 'final_L1_only'))

    def training_step(self,batch,batch_idx):
        metadata,degraded,clean=batch
        supervised=self.net.structure_arm=='supervised'
        if supervised:
            restored,relations=self.net(degraded,return_relations=True)
            auxiliary=relation_loss(relations,clean,metadata[1].to(degraded.device))
        else:
            restored=self.net(degraded)
            auxiliary=restored.new_zeros((),dtype=torch.float32)
        reconstruction=F.l1_loss(restored.float(),clean.float())
        cfg=self.hparams.study_configuration
        ramp=min(1.,self._optimizer_successful_steps/(2*self.hparams.updates_per_epoch))
        weight=cfg['relation_weight']*ramp if supervised else 0.
        loss=reconstruction+weight*auxiliary
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(clean))
        self.log_dict(dict(train_l1=reconstruction,train_relation_kl=auxiliary,
                           train_relation_weight=weight),on_step=False,on_epoch=True,batch_size=len(clean))
        return loss

    def on_train_epoch_start(self):
        self._configure_cart_trainability()
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)
        print(f'Structure matching {self.net.structure_arm}: epoch {self.current_epoch+1}; '
              'decoder+latent+frequency; constant peak LR; original bands',flush=True)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._region_stats={}

    def validation_step(self,batch,batch_idx):
        metadata,degraded,clean=batch
        ids=metadata[1].to(degraded.device)
        restored,relations=self.net(degraded,return_relations=True)
        reference=self._reference_prediction(degraded).float().clamp(0,1)
        restored=restored.float().clamp(0,1);clean=clean.float()
        psnr=-10*(restored-clean).square().mean((1,2,3)).clamp_min(1e-12).log10()
        base_psnr=-10*(reference-clean).square().mean((1,2,3)).clamp_min(1e-12).log10()
        ssim,base_ssim=batch_ssim(restored,clean),batch_ssim(reference,clean)
        for task in TASK_NAMES:
            mask=ids==task
            if not mask.any():continue
            stat=self._validation_stats[task];stat['count']+=int(mask.sum())
            for key,value in [('psnr',psnr),('base_psnr',base_psnr),('ssim',ssim),('base_ssim',base_ssim)]:
                stat[key]+=float(value[mask].sum())
            if task>3:continue
            for prefix,value in [('model',restored),('official',reference)]:
                diagnostics=region_errors(value[mask],clean[mask],degraded[mask].float())
                for name,(measurement,valid) in diagnostics.items():
                    if name.startswith(('near_clean','rain_affected')) and task!=3:continue
                    if not valid.any():continue
                    key=f'val_structure_{TASK_NAMES[task]}_{prefix}_{name}'
                    entry=self._region_stats.setdefault(key,[0.,0])
                    entry[0]+=float(measurement[valid].sum());entry[1]+=int(valid.sum())
            if relations is not None:
                key=f'val_relation_kl_{TASK_NAMES[task]}'
                entry=self._region_stats.setdefault(key,[0.,0])
                entry[0]+=float(relation_loss(relations[mask],clean[mask],ids[mask]))*int(mask.sum())
                entry[1]+=int(mask.sum())

    def on_validation_epoch_end(self):
        deltas={};metrics={}
        for task,name in TASK_NAMES.items():
            s=self._validation_stats[task];n=s['count']
            if not n:raise RuntimeError(f'Missing validation task: {name}')
            deltas[name]=(s['psnr']-s['base_psnr'])/n
            metrics.update({f'val_psnr_{name}':s['psnr']/n,f'val_ssim_{name}':s['ssim']/n,
                            f'val_delta_psnr_{name}':deltas[name],
                            f'val_delta_ssim_{name}':(s['ssim']-s['base_ssim'])/n})
        deltas['denoise']=sum(deltas[f'denoise_{sigma}'] for sigma in (15,25,50))/3
        score=sum(deltas[t] for t in ('denoise','derain','dehaze','deblur','enhance'))/5
        metrics.update(val_score=score,val_macro_delta_psnr=score,val_delta_psnr_denoise=deltas['denoise'])
        metrics.update({k:v[0]/v[1] for k,v in self._region_stats.items()})
        metrics.update({f'val_{k}':v for k,v in self.net.adapter_diagnostics().items()})
        self.log_dict(metrics,on_epoch=True)
        output=Path(self.hparams.study_configuration['report_directory'])
        if self.trainer.sanity_checking:
            atomic_json(output/'initial_validation.json',dict(deltas=deltas,score=score))
            return
        epoch=self.current_epoch+1
        atomic_json(output/f'validation-{epoch:03d}.json',dict(epoch=epoch,deltas=deltas,score=score,
            diagnostics={k:float(v) for k,v in metrics.items() if k.startswith(('val_structure','val_relation','val_local'))}))
        if epoch%5==0:
            history={}
            for path in output.glob('validation-*.json'):
                r=json.loads(path.read_text());history[r['epoch']]=r['deltas']
            event=window_report(history,epoch,start=1)
            if event:
                event['note']='固定验证集；恒定学习率；五类等权选优，无单任务门槛。区域误差仅作诊断。'
                atomic_json(output/(event['key']+'.json'),event)
                print(render(event),flush=True)
                with (output/'reports.log').open('a') as f:f.write(render(event))

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('study_configuration')!=self.hparams.study_configuration:
            raise RuntimeError('Study configuration changed on resume')


def main():
    import train_experiment as shared
    register();torch.set_float32_matmul_precision('high')
    original_parser=shared.build_parser
    initial_epoch=0
    def parser():
        result=original_parser()
        for action in result._actions:
            if action.dest=='precision':action.choices=('bf16-mixed','32-true')
        result.add_argument('--study-config',type=Path,required=True)
        result.set_defaults(initial_sampler_epoch=initial_epoch)
        return result
    args=parser().parse_args();cfg=json.loads(args.study_config.read_text())
    if cfg['study_fingerprint']!=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'}):
        raise RuntimeError('Study configuration fingerprint changed')
    if cfg['source_sha256']!=source_digest() or cfg['training_data_sha256']!=training_data_digest():
        raise RuntimeError('Implementation or training data changed')
    if args.reference_backbone is None or file_digest(args.reference_backbone)!=cfg['official_sha256']:
        raise RuntimeError('Official reference changed')
    if args.init_backbone and file_digest(args.init_backbone)!=cfg['official_sha256']:
        raise RuntimeError('Only official initialization is allowed')
    expected=dict(model_variant=VARIANTS[cfg['arm']],epochs=cfg['epochs'],batch_size=2,
        accumulate_grad_batches=4,samples_per_epoch=3072,patch_size=192,seed=20261013,
        sampling_strategy='original_profile',precision=cfg['precision'],warmup_epochs=0,
        lr=cfg['lr'],cart_backbone_lr=cfg['backbone_lr'],new_module_lr=cfg['new_module_lr'],
        cart_backbone_scope='decoder_latent',cart_train_scope='frequency',cart_task_weight=0.,
        cart_balance_weight=0.,validation_fraction=.1,validation_batch_size=1,checkpoint_policy='compact')
    for key,value in expected.items():
        if getattr(args,key)!=value:raise RuntimeError(f'CLI differs from recipe: {key}')
    if args.resume:initial_epoch=resume_epoch(args.resume,384)
    class Configured(StructureExperiment):
        def __init__(self,*a,**kw):
            super().__init__(*a,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
                lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],
                source_sha256=cfg['source_sha256'],training_data_sha256=cfg['training_data_sha256'],
                official_sha256=cfg['official_sha256'],training_precision=cfg['precision'],**kw)
    old_trainer=shared.pl.Trainer
    class Trainer(old_trainer):
        def __init__(self,*a,**kw):
            kw['num_sanity_val_steps']=0 if args.resume else -1
            for callback in kw.get('callbacks',[]):
                if getattr(callback,'monitor',None)=='val_score':
                    callback.filename='best-balanced-{epoch:03d}-{val_score:.4f}'
            super().__init__(*a,**kw)
    shared.build_parser=parser;shared.AdaIRExperiment=Configured;shared.AdaIRTrainDataset=EpochDataset
    shared.pl.Trainer=Trainer
    try:shared.main()
    finally:shared.pl.Trainer=old_trainer


if __name__=='__main__':main()
