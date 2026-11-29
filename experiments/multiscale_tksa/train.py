"""Offline three-scale TKSA, sigma25-only five-task continuation."""
import json
from pathlib import Path
import torch
from experiments.context_spatial.train import ContextSpatialExperiment
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from experiments.sparse_attention.train import resume_epoch
from experiments.training_reports import window_report,render
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,protocol_digest,file_digest
from .runtime import register,VARIANTS,source_digest,training_data_digest
from .data import FiveTaskDataset,TASK_IDS,TASKS


def guard_best(callback):
    previous=callback.on_validation_end
    def when_sparse(trainer,module):
        if module.net.fully_sparse:previous(trainer,module)
    callback.on_validation_end=when_sparse


class MultiScaleExperiment(ContextSpatialExperiment):
    def __init__(self,*args,study_configuration,**kwargs):
        cfg=study_configuration
        super().__init__(*args,updates_per_epoch=384,warmup_updates=0,lr_start_factor=1.,lr_min_factor=1.,
            study_fingerprint=cfg['study_fingerprint'],source_sha256=cfg['source_sha256'],
            training_data_sha256=cfg['training_data_sha256'],official_sha256=cfg['official_sha256'],
            training_precision=cfg['precision'],**kwargs)
        self.save_hyperparameters(dict(multiscale_tksa_version=1,study_configuration=cfg,
            lr_schedule='constant_peak',selection_rule='mean_of_five_sigma25_tasks_no_gates',
            frequency_definition='trained_soft_bands_preserved',haze_tolerance=None))

    def _record_optimizer_update(self,optimizer,args,kwargs):
        super()._record_optimizer_update(optimizer,args,kwargs)
        self.net.set_multiscale_progress(min(1.,self._optimizer_successful_steps/self.hparams.study_configuration['sparse_updates']))

    def on_train_epoch_start(self):
        self._configure_cart_trainability()
        self.trainer.train_dataloader.sampler.set_epoch(self.hparams.study_configuration['source_epoch']+self.current_epoch)
        print(f'Multiscale TKSA {self.net.scale_arm}, epoch {self.current_epoch+1}; '
              f'five tasks, denoise sigma25 only; decoder+latent+frequency trainable; constant LR; '
              f'fully sparse={self.net.fully_sparse}',flush=True)

    def on_validation_epoch_end(self):
        metrics={};deltas={};absolute={};counts={}
        for task in TASK_IDS:
            name=TASK_NAMES[task];s=self._validation_stats[task];n=s['count']
            if not n:raise RuntimeError('Missing validation task: '+name)
            psnr,ssim=s['psnr']/n,s['ssim']/n
            deltas[name]=(s['psnr']-s['base_psnr'])/n;counts[name]=n
            absolute[name]=dict(psnr=psnr,ssim=ssim)
            metrics.update({f'val_psnr_{name}':psnr,f'val_ssim_{name}':ssim,
                f'val_delta_psnr_{name}':deltas[name],f'val_delta_ssim_{name}':(s['ssim']-s['base_ssim'])/n})
        if any(self._validation_stats[t]['count'] for t in (0,2)):
            raise RuntimeError('Sigma15/50 must not appear in this validation protocol')
        deltas['denoise']=deltas['denoise_25']
        score=sum(deltas[t] for t in ('denoise','derain','dehaze','deblur','enhance'))/5
        metrics.update(val_score=score,val_macro_delta_psnr=score,val_delta_psnr_denoise=deltas['denoise'])
        self.log_dict(metrics,on_epoch=True)
        output=Path(self.hparams.study_configuration['report_directory'])
        record=dict(score=score,metrics=absolute,counts=counts,deltas=deltas,fully_sparse=self.net.fully_sparse,
                    denoise_sigma=25,note='Five fixed validation tasks; deltas vs official; no regression gates.')
        if self.trainer.sanity_checking:
            atomic_json(output/'initial_validation.json',record)
            print('Before any update, donor-preserving initialization:',json.dumps(record),flush=True);return
        epoch=self.current_epoch+1;record['epoch']=epoch
        atomic_json(output/f'validation-{epoch:03d}.json',record)
        print(f'Validation epoch {epoch}: '+json.dumps(absolute),flush=True)
        if epoch%5==0:
            history={}
            for path in output.glob('validation-*.json'):
                row=json.loads(path.read_text());history[row['epoch']]=row['deltas']
            event=window_report(history,epoch,start=1)
            if event:
                event['note']='去噪仅sigma25；两组完整5轮均值；首轮新层稀疏迁移；无自动停训或降LR。'
                atomic_json(output/(event['key']+'.json'),event)
                with (output/'reports.log').open('a') as f:f.write(render(event))
                print(render(event),flush=True)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        hp=checkpoint['hyper_parameters'];cfg=self.hparams.study_configuration
        if hp.get('multiscale_tksa_version')!=1 or hp.get('study_configuration')!=cfg:
            raise RuntimeError('Resume recipe changed')
        state=checkpoint['state_dict']
        expected=min(1.,self._optimizer_successful_steps/cfg['sparse_updates']) if self.net.added_targets else 1.
        if abs(float(state['net._multiscale_progress'])-expected)>1e-6:
            raise RuntimeError('Sparse progress and actual updates disagree')


def main():
    import train_experiment as shared
    register();torch.set_float32_matmul_precision('high')
    original_parser=shared.build_parser;initial_epoch=0
    def parser():
        p=original_parser()
        for action in p._actions:
            if action.dest=='precision':action.choices=('bf16-mixed','32-true')
        p.add_argument('--study-config',type=Path,required=True)
        p.add_argument('--five-task-profile',choices=('uniform_five','preserve_family'),default='uniform_five')
        p.set_defaults(initial_sampler_epoch=initial_epoch)
        return p
    args=parser().parse_args();cfg=json.loads(args.study_config.read_text())
    if cfg['study_fingerprint']!=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'}):raise RuntimeError('Configuration digest changed')
    if cfg['source_sha256']!=source_digest() or cfg['training_data_sha256']!=training_data_digest():raise RuntimeError('Source/data changed')
    if args.reference_backbone is None or file_digest(args.reference_backbone)!=cfg['official_sha256']:raise RuntimeError('Official reference changed')
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Donor checkpoint changed')
    expected=dict(model_variant=VARIANTS[cfg['arm']],epochs=cfg['epochs'],lr=cfg['lr'],cart_backbone_lr=cfg['backbone_lr'],
        new_module_lr=cfg['new_module_lr'],batch_size=2,accumulate_grad_batches=4,samples_per_epoch=3072,
        patch_size=192,seed=20261013,
        sampling_strategy='uniform_restoration' if cfg['five_task_profile']=='uniform_five' else 'original_profile',
        precision=cfg['precision'],warmup_epochs=0,
        cart_backbone_scope='decoder_latent',cart_train_scope='frequency',cart_task_weight=0.,cart_balance_weight=0.,
        validation_fraction=.1,validation_batch_size=1,validation_regression_penalty=0.,checkpoint_policy='compact',de_type=list(TASKS),
        five_task_profile=cfg['five_task_profile'])
    for key,value in expected.items():
        if getattr(args,key)!=value:raise RuntimeError('CLI differs from recipe: '+key)
    if args.resume is None and (args.init_backbone is None or args.init_backbone.resolve()!=Path(cfg['source_checkpoint'])):
        raise RuntimeError('Initialization must use the pinned soft-TKSA donor')
    if args.precision=='bf16-mixed' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):raise RuntimeError('BF16 CUDA GPU required')
    initial_epoch=cfg['source_epoch']+(resume_epoch(args.resume,384) if args.resume else 0)
    class Configured(MultiScaleExperiment):
        def __init__(self,*a,**kw):super().__init__(*a,study_configuration=cfg,**kw)
    old_trainer=shared.pl.Trainer
    class Trainer(old_trainer):
        def __init__(self,*a,**kw):
            kw['num_sanity_val_steps']=0 if args.resume else -1
            for callback in kw.get('callbacks',[]):
                if getattr(callback,'monitor',None)=='val_score':
                    callback.filename='best-balanced-{epoch:03d}-{val_score:.4f}';guard_best(callback)
            super().__init__(*a,**kw)
    bindings={k:getattr(shared,k) for k in ('build_parser','AdaIRExperiment','AdaIRTrainDataset','CompactCheckpointResume')}
    shared.build_parser=parser;shared.AdaIRExperiment=Configured;shared.AdaIRTrainDataset=FiveTaskDataset
    shared.CompactCheckpointResume=BalancedCheckpointResume;shared.pl.Trainer=Trainer
    try:shared.main()
    finally:
        shared.pl.Trainer=old_trainer
        for key,value in bindings.items():setattr(shared,key,value)


if __name__=='__main__':main()
