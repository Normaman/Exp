import json
import hashlib
from pathlib import Path
import torch
from experiments.context_spatial.train import ContextSpatialExperiment
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from experiments.sparse_attention.train import resume_epoch
from experiments.training_reports import window_report,render
from experiments.multiscale_tksa.data import FiveTaskDataset,TASKS,TASK_IDS
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,protocol_digest,file_digest
from .runtime import register,VARIANTS,source_digest,training_data_digest


def guard_best(callback):
    previous=callback.on_validation_end
    def when_fused(trainer,module):
        if module.net.fully_fused:previous(trainer,module)
    callback.on_validation_end=when_fused


class BandInteractionExperiment(ContextSpatialExperiment):
    def __init__(self,*args,study_configuration,**kwargs):
        cfg=study_configuration
        super().__init__(*args,updates_per_epoch=384,warmup_updates=0,lr_start_factor=1.,lr_min_factor=1.,
            study_fingerprint=cfg['study_fingerprint'],source_sha256=cfg['source_sha256'],
            training_data_sha256=cfg['training_data_sha256'],official_sha256=cfg['official_sha256'],
            training_precision=cfg['precision'],**kwargs)
        self.save_hyperparameters(dict(band_interaction_version=1,study_configuration=cfg,
            lr_schedule='constant_peak',selection_rule='five_task_mean_no_gates_fully_fused',
            frequency_definition='trained_soft_bands_preserved',haze_tolerance=None))

    def _record_optimizer_update(self,optimizer,args,kwargs):
        super()._record_optimizer_update(optimizer,args,kwargs)
        self.net.set_fusion_progress(min(1.,self._optimizer_successful_steps/self.hparams.study_configuration['migration_updates']))

    def on_train_epoch_start(self):
        self._configure_cart_trainability()
        self.trainer.train_dataloader.sampler.set_epoch(self.hparams.study_configuration['source_epoch']+self.current_epoch)
        print(f'Band interaction {self.net.band_arm}, epoch {self.current_epoch+1}; '
              f'fre1/fre2/fre3 FreRefine replacement; trained outer dual fusion preserved; fully migrated={self.net.fully_fused}; '
              'sigma25 five tasks, constant LR, decoder+latent+frequency trainable.',flush=True)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start();self._interventions=[];self._audit_indices=set()
        loader=getattr(self.trainer,'val_dataloaders',None)
        if loader is not None:
            dataset=loader.dataset
            for task in TASK_IDS:
                indices=[i for i,s in enumerate(dataset.sample_ids) if s['de_type']==task]
                indices.sort(key=lambda i:hashlib.sha256(f"sf-audit:{dataset.sample_ids[i]['clean_id']}".encode()).digest())
                self._audit_indices.update(indices[:self.hparams.study_configuration['audit_per_task']])

    def validation_step(self,batch,batch_idx):
        captured={}
        handle=self.net.register_forward_hook(lambda m,args,out:captured.update(native=out.detach()))
        try:super().validation_step(batch,batch_idx)
        finally:handle.remove()
        if (self.trainer.sanity_checking or (self.current_epoch+1)%5 or self.net.band_arm=='control'
                or not self.net.fully_fused or batch_idx not in self._audit_indices):return
        modes=('legacy','no_exchange','shuffle_reference','uniform_attention',
               'fre1:no_exchange','fre2:no_exchange','fre3:no_exchange')
        metadata,image,clean=batch;native=captured['native'].float().clamp(0,1)
        mse=lambda out:(out-clean.float()).square().mean().clamp_min(1e-12)
        try:
            for mode in modes:
                self.net.set_audit_mode(mode);changed=self.net(image).float().clamp(0,1)
                self._interventions.append(dict(task=TASK_NAMES[int(metadata[1][0])],image=str(metadata[0][0]),mode=mode,
                    delta_psnr=float(-10*mse(changed).log10()+10*mse(native).log10()),
                    output_change_rms=float((changed-native).square().mean().sqrt())))
        finally:self.net.set_audit_mode('native')

    def on_validation_epoch_end(self):
        metrics={};deltas={};absolute={};counts={}
        for task in TASK_IDS:
            name=TASK_NAMES[task];s=self._validation_stats[task];n=s['count']
            if not n:raise RuntimeError('Missing validation task: '+name)
            absolute[name]=dict(psnr=s['psnr']/n,ssim=s['ssim']/n);counts[name]=n
            deltas[name]=(s['psnr']-s['base_psnr'])/n
            metrics.update({f'val_psnr_{name}':absolute[name]['psnr'],f'val_ssim_{name}':absolute[name]['ssim'],
                f'val_delta_psnr_{name}':deltas[name],f'val_delta_ssim_{name}':(s['ssim']-s['base_ssim'])/n})
        if any(self._validation_stats[t]['count'] for t in (0,2)):raise RuntimeError('Only sigma25 belongs to this protocol')
        deltas['denoise']=deltas['denoise_25'];score=sum(deltas[t] for t in ('denoise','derain','dehaze','deblur','enhance'))/5
        metrics.update(val_score=score,val_macro_delta_psnr=score,val_delta_psnr_denoise=deltas['denoise'])
        self.log_dict(metrics,on_epoch=True)
        output=Path(self.hparams.study_configuration['report_directory'])
        row=dict(score=score,metrics=absolute,counts=counts,deltas=deltas,eligible=self.net.fully_fused,
            fusion_progress=float(self.net._band_progress),denoise_sigma=25)
        if self.trainer.sanity_checking:
            atomic_json(output/'initial_validation.json',row);print('Before updates:',json.dumps(row),flush=True);return
        epoch=self.current_epoch+1;row['epoch']=epoch
        atomic_json(output/f'validation-{epoch:03d}.json',row)
        print(f'Validation epoch{epoch}: '+json.dumps(absolute),flush=True)
        if epoch%5==0:
            history={}
            for path in output.glob('validation-*.json'):
                saved=json.loads(path.read_text());history[saved['epoch']]=saved['deltas']
            event=window_report(history,epoch,start=1)
            if event:
                event['note']=f'Sigma25五任务；前{self.hparams.study_configuration["migration_updates"]/384:g}轮带间交互迁移；不自动降LR/停训。'
                atomic_json(output/(event['key']+'.json'),event)
                with (output/'reports.log').open('a') as f:f.write(render(event))
                print(render(event),flush=True)
            if self._interventions:
                atomic_json(output/f'interventions-{epoch:03d}.json',dict(epoch=epoch,records=self._interventions,
                    note='Positive delta favours intervention. Legacy replaces only FreRefine, retaining current outer dual fusion; '
                         'not an independently trained control. Scoped modes change only the named scale. '
                         'no_exchange removes the second attention layer (same-band for intra, cross-band for inter). '
                         'Interventions can be out of distribution.'))

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        hp=checkpoint['hyper_parameters'];cfg=self.hparams.study_configuration
        if hp.get('band_interaction_version')!=1 or hp.get('study_configuration')!=cfg:raise RuntimeError('Recipe changed')
        expected=1. if self.net.band_arm=='control' else min(1.,self._optimizer_successful_steps/cfg['migration_updates'])
        if abs(float(checkpoint['state_dict']['net._band_progress'])-expected)>1e-6:raise RuntimeError('Fusion progress differs from actual updates')


def main():
    import train_experiment as shared
    register();torch.set_float32_matmul_precision('high')
    old_parser=shared.build_parser;initial_epoch=0
    def parser():
        p=old_parser()
        for action in p._actions:
            if action.dest=='precision':action.choices=('bf16-mixed','32-true')
        p.add_argument('--study-config',type=Path,required=True)
        p.add_argument('--five-task-profile',choices=('uniform_five','preserve_family'),default='uniform_five')
        p.set_defaults(initial_sampler_epoch=initial_epoch);return p
    args=parser().parse_args();cfg=json.loads(args.study_config.read_text())
    if cfg['study_fingerprint']!=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'}):raise RuntimeError('Configuration hash changed')
    if cfg['source_sha256']!=source_digest() or cfg['training_data_sha256']!=training_data_digest():raise RuntimeError('Source/data changed')
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Donor changed')
    if args.reference_backbone is None or file_digest(args.reference_backbone)!=cfg['official_sha256']:raise RuntimeError('Official reference changed')
    expected=dict(model_variant=VARIANTS[cfg['arm']],epochs=cfg['epochs'],lr=cfg['lr'],cart_backbone_lr=cfg['backbone_lr'],
        new_module_lr=cfg['new_module_lr'],batch_size=2,accumulate_grad_batches=4,samples_per_epoch=3072,patch_size=192,
        seed=20261013,sampling_strategy='uniform_restoration' if cfg['five_task_profile']=='uniform_five' else 'original_profile',
        precision=cfg['precision'],warmup_epochs=0,cart_backbone_scope='decoder_latent',cart_train_scope='frequency',
        cart_task_weight=0.,cart_balance_weight=0.,validation_fraction=.1,validation_batch_size=1,
        validation_regression_penalty=0.,checkpoint_policy='compact',de_type=list(TASKS),five_task_profile=cfg['five_task_profile'])
    for key,value in expected.items():
        if getattr(args,key)!=value:raise RuntimeError('CLI differs from recipe: '+key)
    if not args.resume and (args.init_backbone is None or args.init_backbone.resolve()!=Path(cfg['source_checkpoint'])):raise RuntimeError('Wrong initialization')
    if args.precision=='bf16-mixed' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):raise RuntimeError('BF16 CUDA required')
    initial_epoch=cfg['source_epoch']+(resume_epoch(args.resume,384) if args.resume else 0)
    class Configured(BandInteractionExperiment):
        def __init__(self,*a,**kw):super().__init__(*a,study_configuration=cfg,**kw)
    old_trainer=shared.pl.Trainer
    class Trainer(old_trainer):
        def __init__(self,*a,**kw):
            kw['num_sanity_val_steps']=0 if args.resume else -1
            for cb in kw.get('callbacks',[]):
                if getattr(cb,'monitor',None)=='val_score':cb.filename='best-balanced-{epoch:03d}-{val_score:.4f}';guard_best(cb)
            super().__init__(*a,**kw)
    previous={k:getattr(shared,k) for k in ('build_parser','AdaIRExperiment','AdaIRTrainDataset','CompactCheckpointResume')}
    shared.build_parser=parser;shared.AdaIRExperiment=Configured;shared.AdaIRTrainDataset=FiveTaskDataset
    shared.CompactCheckpointResume=BalancedCheckpointResume;shared.pl.Trainer=Trainer
    try:shared.main()
    finally:
        shared.pl.Trainer=old_trainer
        for key,value in previous.items():setattr(shared,key,value)


if __name__=='__main__':main()
