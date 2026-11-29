"""Prepared pure Star/spatial replacements; FP32 full-image validation selects best."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.context_spatial.train import ContextSpatialExperiment
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from experiments.sparse_attention.train import resume_epoch
from experiments.training_reports import window_report, render
from experiments.multiscale_tksa.data import FiveTaskDataset, TASKS, TASK_IDS
from experiments.invariant_encoder.metrics import region_errors
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, protocol_digest, file_digest
from .runtime import register, VARIANTS, source_digest, training_data_digest
from .prepare import check_prepared, paths
from .validation import fp32_evaluation, tensor_metrics, full_validation


def guard_best(callback):
    previous = callback.on_validation_end
    def eligible(trainer, module):
        if module.selection_ready:
            previous(trainer, module)
    callback.on_validation_end = eligible


class StarEncoderExperiment(ContextSpatialExperiment):
    def __init__(self, *args, study_configuration, **kwargs):
        cfg = study_configuration
        super().__init__(*args, updates_per_epoch=384, warmup_updates=0, lr_start_factor=1., lr_min_factor=1.,
            study_fingerprint=cfg['study_fingerprint'], source_sha256=cfg['source_sha256'],
            training_data_sha256=cfg['training_data_sha256'], official_sha256=cfg['official_sha256'],
            training_precision=cfg['precision'], **kwargs)
        self.save_hyperparameters(dict(star_encoder_version=1, study_configuration=cfg, loss='final_L1_only',
            selection_rule='fixed_full_image_fp32_five_task_mean', lr_schedule='constant_peak',
            frequency_definition='trained_soft_bands_preserved', haze_tolerance=None))
        self.selection_ready = False

    def training_step(self, batch, batch_idx):
        _, image, target = batch
        loss = F.l1_loss(self.net(image).float(), target.float())
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(image))
        return loss

    def on_train_epoch_start(self):
        self._configure_cart_trainability(); self.selection_ready = False
        cfg = self.hparams.study_configuration
        self.trainer.train_dataloader.sampler.set_epoch(cfg['source_epoch']+self.current_epoch)
        print(f'Star encoder {self.net.encoder_arm}, epoch{self.current_epoch+1}; four pure main blocks; '
              'all backbone trainable; independent five tasks sigma25; constant LR.',flush=True)

    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        if self.net.encoder_arm != 'control':
            for target in self.net.targets:
                for part in ('attn','ffn'):
                    layer = self.net.get_submodule(target+'.'+part+'.filter')
                    if layer.delta.grad is not None:
                        self.log('gradient_'+target.replace('.','_')+'_'+part+'_filter',
                                 layer.delta.grad.detach().float().norm(),on_step=True,on_epoch=False)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self.selection_ready = False
        self._regions = {}; self._interventions = []; self._audit_indices = set()
        loader = getattr(self.trainer,'val_dataloaders',None)
        if loader is not None:
            for task in (1,3):
                indices = [i for i,s in enumerate(loader.dataset.sample_ids) if s['de_type'] == task]
                indices.sort(key=lambda i:hashlib.sha256(f'star-encoder-audit:{loader.dataset.sample_ids[i]["clean_id"]}'.encode()).digest())
                self._audit_indices.update(indices[:self.hparams.study_configuration['audit_per_task']])

    def validation_step(self, batch, batch_idx):
        meta, image, target = batch
        if len(image) != 1:
            raise RuntimeError('This protocol requires validation batch1')
        task = int(meta[1][0])
        with fp32_evaluation(self.net):
            prediction = self.net(image.float()).float().clamp(0,1)
            reference = self._reference_prediction(image.float()).float().clamp(0,1)
            psnr, ssim = tensor_metrics(prediction,target)
            base_psnr, base_ssim = tensor_metrics(reference,target)
            s = self._validation_stats[task]
            for key,value in dict(psnr=psnr,ssim=ssim,base_psnr=base_psnr,base_ssim=base_ssim,count=1).items():
                s[key] += value
            if task in (1,3):
                for key,(total,count) in region_errors(prediction,target.float(),image.float(),task).items():
                    row = self._regions.setdefault(TASK_NAMES[task]+'_'+key,[0.,0]); row[0] += total; row[1] += count
            if (self.trainer.sanity_checking or self.net.encoder_arm == 'control'
                    or (self.current_epoch+1)%5 or batch_idx not in self._audit_indices):
                return
            try:
                for mode in ('identity_star_filter','identity_ffn_filter','identity_filters',
                             'no_channel_modulation','enc1:identity_filters','enc2:identity_filters'):
                    self.net.set_audit_mode(mode)
                    changed = self.net(image.float()).float().clamp(0,1)
                    value,_ = tensor_metrics(changed,target)
                    self._interventions.append(dict(task=TASK_NAMES[task],image=str(meta[0][0]),mode=mode,
                        delta_psnr=value-psnr,output_change_rms=float((changed-prediction).square().mean().sqrt())))
            finally:
                self.net.set_audit_mode('native')

    def on_validation_epoch_end(self):
        cfg = self.hparams.study_configuration; output = Path(cfg['report_directory'])
        absolute, deltas = {}, {}
        for task in TASK_IDS:
            s = self._validation_stats[task]; n = s['count']; name = TASK_NAMES[task]
            if not n: raise RuntimeError('Missing validation task '+name)
            absolute[name] = dict(psnr=s['psnr']/n,ssim=s['ssim']/n,count=n)
            deltas[name] = (s['psnr']-s['base_psnr'])/n
        deltas['denoise'] = deltas['denoise_25']
        self.log_dict({f'val_psnr_{t}':r['psnr'] for t,r in absolute.items()},on_epoch=True)
        self.log_dict({f'val_ssim_{t}':r['ssim'] for t,r in absolute.items()},on_epoch=True)
        diagnostics = {k:v[0]/v[1] for k,v in self._regions.items()}
        crop = dict(epoch=self.current_epoch+1,metrics=absolute,deltas=deltas,diagnostics=diagnostics,
                    protocol='FP32 skimage metrics, fixed192 center crops, trends only; not checkpoint selection')
        if self.trainer.sanity_checking:
            atomic_json(output/'initial_validation.json',crop)
        else:
            atomic_json(output/f'validation-{self.current_epoch+1:03d}.json',crop)
        print('Crop validation: '+json.dumps(absolute),flush=True)
        epoch = self.current_epoch+1
        if self.trainer.sanity_checking or epoch%cfg['full_validation_every'] == 0:
            full = full_validation(self.net,self._reference_net,cfg); full['epoch'] = epoch
            if self.trainer.sanity_checking:
                atomic_json(output/'initial_full_validation.json',full)
            else:
                atomic_json(output/f'full-validation-{epoch:03d}.json',full)
                self.log('val_score',full['score'],on_epoch=True)
                self.selection_ready = True
            print('Full-image validation: '+json.dumps(dict(score=full['score'],delta_vs_source=full['delta_vs_source'],
                                                          metrics=full['metrics']['current'])),flush=True)
        if not self.trainer.sanity_checking and epoch%5 == 0:
            history = {json.loads(p.read_text())['epoch']:json.loads(p.read_text())['deltas'] for p in output.glob('validation-*.json')}
            event = window_report(history,epoch,start=1)
            if event:
                event['note'] = 'Crop trends only; best selected by separate FP32 full-image validation. No automatic LR decrease/stopping.'
                atomic_json(output/(event['key']+'.json'),event)
                with (output/'reports.log').open('a') as f: f.write(render(event))
                print(render(event),flush=True)
            if self._interventions:
                atomic_json(output/f'interventions-{epoch:03d}.json',dict(epoch=epoch,records=self._interventions,
                    note='Positive intervention-native delta favours intervention; diagnostic, not selection.'))

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        hp = checkpoint['hyper_parameters']
        if hp.get('star_encoder_version') != 1 or hp.get('study_configuration') != self.hparams.study_configuration:
            raise RuntimeError('Star encoder recipe/version changed')


def main():
    import train_experiment as shared
    register(); torch.set_float32_matmul_precision('high')
    old_parser = shared.build_parser; initial_epoch = 0
    def parser():
        p = old_parser()
        for action in p._actions:
            if action.dest == 'precision': action.choices = ('bf16-mixed','32-true')
        p.add_argument('--study-config',type=Path,required=True)
        p.add_argument('--five-task-profile',choices=('uniform_five',),default='uniform_five')
        p.set_defaults(initial_sampler_epoch=initial_epoch)
        return p
    args = parser().parse_args(); cfg = json.loads(args.study_config.read_text())
    if cfg['study_fingerprint'] != protocol_digest({k:v for k,v in cfg.items() if k != 'study_fingerprint'}):
        raise RuntimeError('Configuration signature changed')
    if cfg['source_sha256'] != source_digest() or cfg['training_data_sha256'] != training_data_digest():
        raise RuntimeError('Source/data changed')
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256'] or not check_prepared(cfg):
        raise RuntimeError('Missing/changed source or approved preparation result')
    expected = dict(model_variant=VARIANTS[cfg['arm']],epochs=cfg['epochs'],lr=cfg['lr'],cart_backbone_lr=cfg['backbone_lr'],
        new_module_lr=cfg['new_module_lr'],batch_size=2,accumulate_grad_batches=4,samples_per_epoch=3072,patch_size=192,
        seed=20261013,sampling_strategy='uniform_restoration',precision=cfg['precision'],warmup_epochs=0,
        cart_backbone_scope='all',cart_train_scope='frequency',cart_task_weight=0.,cart_balance_weight=0.,
        validation_fraction=.1,validation_batch_size=1,validation_regression_penalty=0.,checkpoint_policy='compact',
        de_type=list(TASKS),five_task_profile='uniform_five')
    for key,value in expected.items():
        if getattr(args,key) != value: raise RuntimeError('CLI differs from recorded recipe: '+key)
    if args.reference_backbone is None or file_digest(args.reference_backbone) != cfg['official_sha256']:
        raise RuntimeError('Official reference changed')
    if not args.resume and (args.init_backbone is None or args.init_backbone.resolve() != paths(cfg)[1].resolve()):
        raise RuntimeError('Formal training must start from prepared pure weights')
    if not torch.cuda.is_available() or (args.precision == 'bf16-mixed' and not torch.cuda.is_bf16_supported()):
        raise RuntimeError('Compatible CUDA required for this offline training recipe')
    initial_epoch = cfg['source_epoch']+(resume_epoch(args.resume,384) if args.resume else 0)
    class Configured(StarEncoderExperiment):
        def __init__(self,*a,**kw): super().__init__(*a,study_configuration=cfg,**kw)
    old_trainer = shared.pl.Trainer
    class Trainer(old_trainer):
        def __init__(self,*a,**kw):
            kw['num_sanity_val_steps'] = 0 if args.resume else -1
            for cb in kw.get('callbacks',[]):
                if getattr(cb,'monitor',None) == 'val_score':
                    cb.filename = 'best-balanced-{epoch:03d}-{val_score:.4f}'; guard_best(cb)
            super().__init__(*a,**kw)
    previous = {k:getattr(shared,k) for k in ('build_parser','AdaIRExperiment','AdaIRTrainDataset','CompactCheckpointResume')}
    shared.build_parser = parser; shared.AdaIRExperiment = Configured; shared.AdaIRTrainDataset = FiveTaskDataset
    shared.CompactCheckpointResume = BalancedCheckpointResume; shared.pl.Trainer = Trainer
    try: shared.main()
    finally:
        shared.pl.Trainer = old_trainer
        for key,value in previous.items(): setattr(shared,key,value)


if __name__ == '__main__':
    main()
