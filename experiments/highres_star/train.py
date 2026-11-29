"""Joint encoder/decoder continuation; final L1 only, fixed group learning rates."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from experiments.structure_matching.train import StructureExperiment
from experiments.context_spatial.train import resume_epoch
from experiments.official_msfn.data import EpochDataset
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,protocol_digest,file_digest
from .runtime import register,VARIANTS,source_digest,training_data_digest


class StarDetailExperiment(StructureExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.save_hyperparameters(dict(highres_star_version=1,loss='final_L1_only',
                                      lr_schedule='constant_peak'))

    def training_step(self,batch,batch_idx):
        _,degraded,clean=batch
        restored,stats=self.net(degraded,return_aux=True)
        loss=F.l1_loss(restored.float(),clean.float())
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(clean))
        self.log_dict({'train_l1':loss,**{'train_fusion_'+k:v for k,v in stats.items()}},
                      on_step=False,on_epoch=True,batch_size=len(clean))
        return loss

    def on_before_optimizer_step(self,optimizer):
        super().on_before_optimizer_step(optimizer)
        # No per-parameter CPU synchronizations or gradient surgery.
        for prefix,label in [('context_encoder.','context'),('encoder_fusion.','fusion'),
                             ('encoder_level','original_encoder'),('context_encoder.detail_encoder.value_encoder.','highres_content'),
                             ('context_encoder.detail_encoder.descriptor.','highres_descriptor'),('context_encoder.detail_encoder.references.','highres_references'),
                             ('context_encoder.detail_encoder.core.attn.','star_spatial_frequency'),
                             ('context_encoder.detail_encoder.core.ffn.','star_dffn'),
                             ('context_encoder.detail_encoder.core.attn.fft_FSAS','star_frequency_filter'),
                             ('context_encoder.detail_encoder.core.ffn.fft','star_ffn_filter'),
                             ('context_encoder.detail_encoder.core.attn.spatial.','star_spatial_gate'),
                             ('context_encoder.detail_encoder.core.attn.plain_channel.','star_channel_modulation'),
                             ('full_resolution_fusion.','full_resolution_fusion'),('context_encoder.stages.0.detail_project.','detail_down_projection')]:
            terms=[p.grad.detach().float().square().sum() for n,p in self.net.named_parameters()
                   if n.startswith(prefix) and p.grad is not None]
            if terms:self.log('gradient_'+label,torch.stack(terms).sum().sqrt(),on_step=True,on_epoch=False)

    def on_train_epoch_start(self):
        self._configure_cart_trainability()
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)
        print(f'High-resolution restoration {self.net.structure_arm}; epoch {self.current_epoch+1}; '
              'original encoder+latent+decoder+frequency and new modules trainable; constant LR; L1.',flush=True)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._interventions=[];self._audit_indices=set()
        loader=getattr(self.trainer,'val_dataloaders',None)
        if loader is not None and self.net.structure_arm!='control':
            dataset=loader.dataset
            for task in range(4):
                indices=[i for i,s in enumerate(dataset.sample_ids) if s['de_type']==task]
                indices.sort(key=lambda i:hashlib.sha256(
                    f"multiscale:{dataset.sample_ids[i]['clean_id']}".encode()).digest())
                self._audit_indices.update(indices[:self.hparams.study_configuration['audit_per_task']])

    def validation_step(self,batch,batch_idx):
        captured={}
        def capture(module,args,output):
            captured['native']=(output[0] if isinstance(output,tuple) else output).detach()
        handle=self.net.register_forward_hook(capture)
        try:super().validation_step(batch,batch_idx)
        finally:handle.remove()
        if self.trainer.sanity_checking or (self.current_epoch+1)%5 or batch_idx not in self._audit_indices:return
        metadata,degraded,clean=batch
        native=captured['native'].float().clamp(0,1)
        mse=lambda y:(y-clean.float()).square().mean().clamp_min(1e-12)
        layer=self.net.context_encoder;previous=layer.audit_mode
        if self.net.structure_arm=='star':modes=('bypass','no_core','identity_star_filter','identity_ffn_filter','no_channel_modulation','no_fine_fusion','no_coarse_injection')
        elif self.net.structure_arm=='match':modes=('bypass','self','uniform','shuffle','no_fine_fusion','no_coarse_injection')
        else:modes=('bypass','no_core','no_fine_fusion','no_coarse_injection')
        try:
            for mode in modes:
                layer.audit_mode=mode
                changed=self.net(degraded).float().clamp(0,1)
                self._interventions.append(dict(task=TASK_NAMES[int(metadata[1][0])],image=str(metadata[0][0]),
                    scale=1,mode=mode,delta_psnr=float(-10*mse(changed).log10()+10*mse(native).log10()),
                    output_change_rms=float((changed-native).square().mean().sqrt())))
        finally:layer.audit_mode=previous

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if self._interventions:
            summaries=[]
            for task,scale,mode in sorted({(r['task'],r['scale'],r['mode']) for r in self._interventions}):
                rows=[r for r in self._interventions if (r['task'],r['scale'],r['mode'])==(task,scale,mode)]
                summaries.append(dict(task=task,scale=scale,mode=mode,count=len(rows),
                    mean_delta_psnr=sum(r['delta_psnr'] for r in rows)/len(rows),
                    native_better_count=sum(r['delta_psnr']<0 for r in rows)))
            atomic_json(Path(self.hparams.study_configuration['report_directory'])/f'fusion-audit-{self.current_epoch+1:03d}.json',
                dict(epoch=self.current_epoch+1,comparisons=self._interventions,summary=summaries,
                     note='Intervention-native; positive favours intervention. Fixed validation rain/noise only; diagnostic, never selection.'))
            print('Multiscale interventions:',json.dumps(summaries),flush=True)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('highres_star_version')!=1:
            raise RuntimeError('Wrong multiscale encoder version')


def main():
    import train_experiment as shared
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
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
    from experiments.cross_scale_encoder.runtime import source_digest as carrier_digest
    if cfg['carrier_source_sha256']!=carrier_digest():raise RuntimeError('Carrier implementation changed')
    if args.init_backbone and file_digest(args.init_backbone)!=cfg['initial_sha256']:
        raise RuntimeError('Initial trained carrier changed')
    expected=dict(model_variant=VARIANTS[cfg['arm']],epochs=cfg['epochs'],batch_size=2,
        accumulate_grad_batches=4,samples_per_epoch=3072,patch_size=192,seed=20261013,
        sampling_strategy='original_profile',precision=cfg['precision'],warmup_epochs=0,
        lr=cfg['lr'],cart_backbone_lr=cfg['backbone_lr'],new_module_lr=cfg['new_module_lr'],
        cart_backbone_scope='all',cart_train_scope='frequency',cart_task_weight=0.,
        cart_balance_weight=0.,validation_fraction=.1,validation_batch_size=1,checkpoint_policy='compact')
    for key,value in expected.items():
        if getattr(args,key)!=value:raise RuntimeError(f'CLI differs from recipe: {key}')
    if args.resume:initial_epoch=resume_epoch(args.resume,384)
    class Configured(StarDetailExperiment):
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
    old_bindings={key:getattr(shared,key) for key in ('build_parser','AdaIRExperiment','AdaIRTrainDataset','CompactCheckpointResume')}
    shared.CompactCheckpointResume=BalancedCheckpointResume
    shared.build_parser=parser;shared.AdaIRExperiment=Configured;shared.AdaIRTrainDataset=EpochDataset
    shared.pl.Trainer=Trainer
    try:shared.main()
    finally:
        shared.pl.Trainer=old_trainer
        for key,value in old_bindings.items():setattr(shared,key,value)


if __name__=='__main__':main()
