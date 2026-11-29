"""GT-supervised re-adaptation, explicitly accepting a failed-fit best state.

No teacher fitting is executed. Validation references the original source
AND the supervised starting state so recovery is not confused with improvement.
"""
import argparse
import json
from pathlib import Path
import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from experiments.stage_adaptir.train import Experiment as ArchitectureExperiment,FullImageBest
from experiments.multiscale_tksa.data import FiveTaskDataset
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from train_experiment import make_latest_checkpoint
from utils.evaluation_progress import atomic_json
from .model import AdaIR,PREFIX,VERSION
from .runtime import (ROOT,validate_configuration,load_initialization,native_checkpoint,
                      data_args,warmup_factor,peak_rates)


def optimizer_groups(net,cfg):
    groups={name:[] for name in peak_rates(cfg)}
    for name,p in net.named_parameters():
        if not p.requires_grad:continue
        # Existing Star/TKSA/cutoff adapters are pretrained, NOT new operators.
        group=('new_modules' if net.is_replacement_parameter(name) else
               'frequency_shared' if name.startswith(('fre1.','fre2.','fre3.')) else 'main_backbone')
        groups[group].append(p)
    rates=peak_rates(cfg)
    return [dict(params=values,name=name,lr=rates[name]) for name,values in groups.items() if values]


class Experiment(ArchitectureExperiment):
    def __init__(self,cfg):
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(dict(model_variant=cfg['model_variant'],study_configuration=cfg,
            stage_adaptir_joint_version=VERSION,lr_schedule='update_warmup_then_constant_peaks',
            all_active_backbone_unfrozen=True,teacher_fitting_executed=False))
        self.net=AdaIR(configuration=PREFIX+cfg['arm'])
        self.cfg=cfg;self.selection_ready=False;self.successful_updates=0
        self.initial_crop=None;self.validated_epoch=0
        object.__setattr__(self,'_official',None)

    def configure_optimizers(self):
        optimizer=torch.optim.AdamW(optimizer_groups(self.net,self.cfg),weight_decay=.01)
        optimizer.register_step_post_hook(self._record_step)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:warmup_factor(step,self.cfg))
        return dict(optimizer=optimizer,lr_scheduler=dict(scheduler=scheduler,interval='step',frequency=1))

    def on_train_epoch_start(self):
        self.selection_ready=False
        self.trainer.train_dataloader.sampler.set_epoch(self.cfg['source_epoch']+self.current_epoch)
        micro=self.cfg['samples_per_epoch']//self.cfg['batch_size']
        print(f'Stage-AdaptIR GT joint {self.cfg["arm"]}: epoch {self.current_epoch+1}/{self.cfg["epochs"]}; '
              f'{micro} microbatches / {micro//self.cfg["accumulate_grad_batches"]} updates; '
              f'fit BEST step={self.cfg["fit_selected_step"]}, NO refitting; '
              'all active parameters unfrozen, GT L1, warmup then constant peaks.',flush=True)

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        epoch=self.current_epoch+1
        path=Path(self.cfg['report_directory'])/('initial_validation.json' if self.trainer.sanity_checking
                                                else f'validation-{epoch:03d}.json')
        data=json.loads(path.read_text())
        data['protocol']='Fixed192 holdout; deltas vs accepted fit-best supervised starting state. '
        data['protocol']+='Recovery is NOT improvement vs original source; see FP32 full-image delta_vs_source.'
        data['fit_selected_step']=self.cfg['fit_selected_step']
        data['fit_gate_passed']=self.cfg['fit_gate_passed']
        atomic_json(path,data)
        print('Metric reference: crop deltas are vs fitted initialization; only full-image delta_vs_source '
              'measures improvement over the original pretrained starting network.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-config',type=Path,required=True);parser.add_argument('--resume',type=Path)
    args=parser.parse_args();cfg=json.loads(args.study_config.read_text());validate_configuration(cfg)
    if not torch.cuda.is_available():raise RuntimeError('Offline formal training requires CUDA')
    if cfg['precision']=='bf16-mixed' and not torch.cuda.is_bf16_supported():raise RuntimeError('Use FP32 with a new tag')
    epoch=0
    if args.resume:_,epoch=native_checkpoint(args.resume,cfg)
    pl.seed_everything(cfg['seed'],workers=True);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    module=Experiment(cfg)
    if not args.resume:load_initialization(module.net,cfg)
    print('Parameters: '+json.dumps(module.net.parameter_summary()),flush=True)
    print('Peak rates: '+json.dumps(peak_rates(cfg))+'; warmup updates='+str(cfg['warmup_updates']),flush=True)
    dataset=FiveTaskDataset(data_args(cfg,'train',epoch));validation=FiveTaskDataset(data_args(cfg,'validation'))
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
        num_sanity_val_steps=0 if args.resume else -1,log_every_n_steps=16,enable_model_summary=False)
    trainer.fit(module,train_dataloaders=loader(dataset,True),val_dataloaders=loader(validation,False),ckpt_path=args.resume)


if __name__=='__main__':main()
