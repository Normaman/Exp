"""User-launched five-task stage-reconstruction training, L1 only."""
import argparse
import json
from pathlib import Path
import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from evaluate_experiment import clean_state_dict
from train_experiment import make_latest_checkpoint
from experiments.adaptive_kernel.train import Experiment as BaseExperiment,FullImageBest,optimizer_groups
from experiments.multiscale_tksa.data import FiveTaskDataset
from experiments.star_encoder.validation import fp32_evaluation,tensor_metrics
from experiments.invariant_encoder.metrics import region_errors
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import AdaIR,PREFIX,VERSION
from .runtime import ROOT,validate_configuration,check_prepared,prepared_paths,native_checkpoint,data_args,load_payload


class Experiment(BaseExperiment):
    def __init__(self,cfg):
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(dict(model_variant=cfg['model_variant'],study_configuration=cfg,
            stage_adaptir_version=VERSION,lr_schedule='constant_group_peak',all_active_backbone_unfrozen=True))
        self.net=AdaIR(configuration=PREFIX+cfg['arm'])
        self.cfg=cfg;self.selection_ready=False;self.successful_updates=0
        self.initial_crop=None;self.validated_epoch=0
        object.__setattr__(self,'_official',None)

    def on_train_epoch_start(self):
        self.selection_ready=False
        self.trainer.train_dataloader.sampler.set_epoch(self.cfg['source_epoch']+self.current_epoch)
        micro=self.cfg['samples_per_epoch']//self.cfg['batch_size']
        print(f'Stage-AdaptIR {self.cfg["arm"]}: epoch {self.current_epoch+1}/{self.cfg["epochs"]}; '
              f'{micro} microbatches / {micro//self.cfg["accumulate_grad_batches"]} updates; '
              '3 Fre + 15 decoder MDTA replaced, TKSA/soft bands retained, L1, all unfrozen, constant LR.',flush=True)

    def on_before_optimizer_step(self,optimizer):
        super().on_before_optimizer_step(optimizer)
        torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']],
                                       self.cfg['gradient_clip'],error_if_nonfinite=True)

    def validation_step(self,batch,batch_idx):
        meta,image,target=batch;task=int(meta[1][0])
        with fp32_evaluation(self.net):
            prediction=self.net(image.float()).float().clamp(0,1)
            psnr,ssim=tensor_metrics(prediction,target)
            self.rows.append(dict(task=task,psnr=psnr,ssim=ssim))
            if task in (1,3):
                for name,(total,count) in region_errors(prediction,target.float(),image.float(),task).items():
                    key=TASK_NAMES[task]+'_'+name;pair=self.regions.setdefault(key,[0.,0]);pair[0]+=total;pair[1]+=count
            if self.trainer.sanity_checking or (self.current_epoch+1)%5 or batch_idx not in self.audit_indices:return
            try:
                for mode in ('flat_groups','shuffle_condition','zero_condition','kernel_identity'):
                    self.net.set_kernel_mode(mode)
                    changed=self.net(image.float()).float().clamp(0,1)
                    score,_=tensor_metrics(changed,target)
                    self.interventions.append(dict(task=TASK_NAMES[task],image=str(meta[0][0]),mode=mode,
                        delta_psnr=score-psnr,output_change_rms=float((changed-prediction).square().mean().sqrt())))
            finally:self.net.set_kernel_mode('native')

    def on_validation_epoch_end(self):
        # Same held-out crop metrics, region proxies, 208-image FP32 selection,
        # finite-update accounting and five-epoch reports as the prior study.
        super().on_validation_epoch_end()
        if not self.trainer.sanity_checking and (self.current_epoch+1)%5==0:
            atomic_json(Path(self.cfg['report_directory'])/f'interventions-{self.current_epoch+1:03d}.json',
                dict(records=self.interventions,note='Training-side sensitivity only. Flatten kernel frequency gains; '
                     'spatially shuffle/zero learned band conditions; replace kernels by identity. '
                     'Conditions are not semantic confidence; do not infer a unique damage layer.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-config',type=Path,required=True);parser.add_argument('--resume',type=Path)
    args=parser.parse_args();cfg=json.loads(args.study_config.read_text());validate_configuration(cfg)
    if not check_prepared(cfg):raise RuntimeError('Approved COMMON migration required')
    if not torch.cuda.is_available():raise RuntimeError('Offline formal training requires CUDA')
    if cfg['precision']=='bf16-mixed' and not torch.cuda.is_bf16_supported():raise RuntimeError('Use FP32 with a new tag')
    epoch=0
    if args.resume:_,epoch=native_checkpoint(args.resume,cfg)
    pl.seed_everything(cfg['seed'],workers=True);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    module=Experiment(cfg)
    if not args.resume:module.net.load_migration(clean_state_dict(load_payload(prepared_paths(cfg)[1])))
    print('Parameters: '+json.dumps(module.net.parameter_summary()),flush=True)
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
        num_sanity_val_steps=0 if args.resume else -1,log_every_n_steps=50,enable_model_summary=False)
    trainer.fit(module,train_dataloaders=loader(dataset,True),val_dataloaders=loader(validation,False),ckpt_path=args.resume)


if __name__=='__main__':main()
