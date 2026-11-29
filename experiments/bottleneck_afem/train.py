"""Offline pre-Fre1 insertion study: identity init, no fitting, L1-only training."""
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
from .runtime import ROOT,validate_configuration,check_initialization,native_checkpoint,data_args,load_payload


class Experiment(BaseExperiment):
    # Reuse unchanged L1 step, AdamW grouping/counters, finite-gradient checks
    # and strict hparam restore; no monkey-patching of earlier experiment code.
    def __init__(self,cfg,source_state=None):
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(dict(model_variant=cfg['model_variant'],study_configuration=cfg,
            bottleneck_afem_version=VERSION,lr_schedule='constant_group_peak',all_active_backbone_unfrozen=True))
        self.net=AdaIR(configuration=PREFIX+cfg['arm'],source_state=source_state)
        self.cfg=cfg;self.selection_ready=False;self.successful_updates=0
        self.initial_crop=None;self.validated_epoch=0
        object.__setattr__(self,'_official',None)

    def on_train_epoch_start(self):
        self.selection_ready=False
        self.trainer.train_dataloader.sampler.set_epoch(self.cfg['source_epoch']+self.current_epoch)
        micro=self.cfg['samples_per_epoch']//self.cfg['batch_size']
        print(f'Bottleneck {self.cfg["arm"]}: epoch {self.current_epoch+1}/{self.cfg["epochs"]}; '
              f'{micro} microbatches / {micro//self.cfg["accumulate_grad_batches"]} updates; '
              'BEFORE original Fre1, ALL Fre retained, L1 only, all active backbone unfrozen, constant LR.',flush=True)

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
            captured={}
            def capture(module,inputs):captured['latent']=inputs[0].detach()
            enhancer=self.net.bottleneck_enhancer
            handle=enhancer.register_forward_pre_hook(capture)
            modes=['bypass_all','bypass_afem','flat_groups','shuffle_gains']
            if self.cfg['arm']=='rfem_afem':modes.insert(1,'bypass_rfem')
            try:
                for mode in modes:
                    self.net.set_bottleneck_audit_mode(mode)
                    changed=self.net(image.float()).float().clamp(0,1)
                    score,_=tensor_metrics(changed,target)
                    self.interventions.append(dict(task=TASK_NAMES[task],image=str(meta[0][0]),mode=mode,
                        delta_psnr=score-psnr,output_change_rms=float((changed-prediction).square().mean().sqrt())))
            finally:self.net.set_bottleneck_audit_mode('native');handle.remove()
            latent=captured['latent'];expanded=enhancer.rfem(latent)
            self.interventions.append(dict(task=TASK_NAMES[task],image=str(meta[0][0]),mode='module_statistics',
                rfem_update_rms=float((expanded-latent).square().mean().sqrt()),
                **enhancer.afem.diagnostics(expanded)))

    def on_validation_epoch_end(self):
        root=Path(self.cfg['report_directory']);epoch=self.current_epoch+1;metrics={}
        for task in TASK_IDS:
            rows=[r for r in self.rows if r['task']==task]
            if not rows:raise RuntimeError('Missing validation task')
            metrics[TASK_NAMES[task]]=dict(psnr=sum(r['psnr'] for r in rows)/len(rows),
                ssim=sum(r['ssim'] for r in rows)/len(rows),count=len(rows))
        if self.trainer.sanity_checking:self.initial_crop=metrics
        if self.initial_crop is None:raise RuntimeError('Resume lacks identity initialization baseline')
        deltas={t:r['psnr']-self.initial_crop[t]['psnr'] for t,r in metrics.items()};deltas['denoise']=deltas['denoise_25']
        data=dict(epoch=epoch,metrics=metrics,deltas=deltas,diagnostics={k:v[0]/v[1] for k,v in self.regions.items()},
            protocol='Fixed192 training-side crops; deltas vs identity initialization/source on SAME crops; NOT official/test')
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
            if not self.trainer.sanity_checking:self.log('val_score',full['score'],on_epoch=True);self.selection_ready=True
            print('Full-image validation: '+json.dumps(dict(score=full['score'],delta_vs_source=full['delta_vs_source'])),flush=True)
        if not self.trainer.sanity_checking:
            self.validated_epoch=epoch
            if epoch%5==0:
                history={int(p.stem.split('-')[-1]):json.loads(p.read_text())['deltas'] for p in root.glob('validation-*.json')}
                event=window_report(history,epoch,start=1)
                if event:
                    event['note']='固定裁块，相对恒等初始化起点；最优仅由FP32整图验证选择。仅汇报，不自动降LR或停训。'
                    atomic_json(root/f'window-{epoch:03d}.json',event);print(render(event),flush=True)
                    with (root/'reports.log').open('a') as handle:handle.write(render(event))
                atomic_json(root/f'interventions-{epoch:03d}.json',dict(records=self.interventions,
                    note='Training-side inference sensitivity, not causal failure localization. '
                         'Bypass modules / flatten frequency gains / misalign gain positions; '
                         'do not treat adaptive gains as semantic confidence or guarantee of preserved structure.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-config',type=Path,required=True);parser.add_argument('--resume',type=Path)
    args=parser.parse_args();cfg=json.loads(args.study_config.read_text());validate_configuration(cfg)
    if not check_initialization(cfg):raise RuntimeError('Successful identity initialization audit required')
    if not torch.cuda.is_available():raise RuntimeError('Offline formal training requires CUDA')
    if cfg['precision']=='bf16-mixed' and not torch.cuda.is_bf16_supported():raise RuntimeError('Use FP32 with a new tag')
    epoch=0
    if args.resume:_,epoch=native_checkpoint(args.resume,cfg)
    pl.seed_everything(cfg['seed'],workers=True);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    state=None if args.resume else clean_state_dict(load_payload(cfg['source_checkpoint']))
    module=Experiment(cfg,source_state=state);del state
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
