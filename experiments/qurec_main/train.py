"""Primary decoder attention replacement; reconstruction and optional weak prototype semantics."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.structure_matching.train import StructureExperiment
from experiments.context_spatial.train import resume_epoch
from experiments.official_msfn.data import EpochDataset
from experiments.training_reports import window_report,render
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,protocol_digest,file_digest
from .runtime import register,VARIANTS,source_digest,training_data_digest
from .model import TARGET
from .prototypes import auxiliary_losses
from .losses import bounded_router_auxiliary


def guard_best_checkpoint(callback):
    previous=callback.on_validation_end
    def save_when_pure(trainer,module):
        if module.net.replacement_complete:previous(trainer,module)
    callback.on_validation_end=save_when_pure


class QuReCExperiment(StructureExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        guided=self.net.structure_arm=='guided'
        self.save_hyperparameters(dict(qurec_main_version=1,lr_schedule='constant_peak',
            loss='L1+weak_image_matching+small_balance' if guided else 'final_L1_only',
            best_selection_stage='alpha1 only; no task regression gates'))
        self.net.set_replacement_progress(0.)

    def _record_optimizer_update(self,optimizer,args,kwargs):
        super()._record_optimizer_update(optimizer,args,kwargs)
        self.net.set_replacement_progress(min(1.,self._optimizer_successful_steps/self.hparams.study_configuration['replacement_updates']))

    def training_step(self,batch,batch_idx):
        metadata,degraded,clean=batch
        restored,stats=self.net(degraded,return_aux=True)
        reconstruction=F.l1_loss(restored.float(),clean.float())
        zero=reconstruction.new_zeros(());matching=balance=accuracy=zero
        cfg=self.hparams.study_configuration
        ramp=min(1.,self._optimizer_successful_steps/cfg['replacement_updates'])
        if self.net.structure_arm=='guided':
            matching,balance,accuracy=auxiliary_losses(stats.pop('route_probabilities'),metadata[1].to(degraded.device))
        weighted=ramp*(cfg['matching_weight']*matching+cfg['balance_weight']*balance)
        budget={}
        if self.net.structure_arm=='guided' and (cfg['matching_weight'] or cfg['balance_weight']):
            loss,budget=bounded_router_auxiliary(reconstruction,weighted,self.net.get_submodule(TARGET).replacement,cfg['auxiliary_gradient_fraction'])
        else:loss=reconstruction
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(clean))
        self.log_dict(dict(train_l1=reconstruction,train_matching=matching,train_balance=balance,train_route_accuracy=accuracy,
            train_matching_weight=ramp*cfg['matching_weight'],train_replacement_progress=self.net.adapter_diagnostics()['local_replacement_progress'],
            **{'train_attention_'+key:value for key,value in stats.items()},**{'train_'+key:value for key,value in budget.items()}),on_step=False,on_epoch=True,batch_size=len(clean))
        return loss

    def on_before_optimizer_step(self,optimizer):
        super().on_before_optimizer_step(optimizer)
        for label,suffix in [('replacement',''),('query_router','router_proj.'),('prompt','prompt_proj.'),
                             ('local_gate','local_gate_alpha'),('global_gate','global_gate_alpha'),
                             ('local_prior','learnable_tokens_local'),('global_prior','learnable_tokens_global')]:
            terms=[p.grad.detach().float().square().sum() for name,p in self.net.named_parameters()
                   if name.startswith(TARGET+'.replacement.'+suffix) and p.grad is not None]
            if terms:self.log('gradient_'+label,torch.stack(terms).sum().sqrt(),on_step=False,on_epoch=True,batch_size=8)

    def on_train_epoch_start(self):
        self._configure_cart_trainability();self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)
        print(f'QuReC-main {self.net.structure_arm}; epoch {self.current_epoch+1}; target={TARGET}; '
              f'pure replacement={self.net.replacement_complete}; all backbone trainable; constant LR.',flush=True)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start();self._interventions=[];self._audit_indices=set()
        loader=getattr(self.trainer,'val_dataloaders',None)
        if loader is not None:
            dataset=loader.dataset
            for task in range(4):
                indices=[i for i,s in enumerate(dataset.sample_ids) if s['de_type']==task]
                indices.sort(key=lambda i:hashlib.sha256(f"qurec-main:{dataset.sample_ids[i]['clean_id']}".encode()).digest())
                self._audit_indices.update(indices[:self.hparams.study_configuration['audit_per_task']])

    def validation_step(self,batch,batch_idx):
        captured={}
        def capture(module,args,output):captured['native']=(output[0] if isinstance(output,tuple) else output).detach()
        handle=self.net.register_forward_hook(capture)
        try:super().validation_step(batch,batch_idx)
        finally:handle.remove()
        if (self.trainer.sanity_checking or (self.current_epoch+1)%5 or batch_idx not in self._audit_indices
                or self.net.structure_arm=='control' or not self.net.replacement_complete):return
        metadata,degraded,clean=batch;native=captured['native'].float().clamp(0,1)
        mse=lambda out:(out-clean.float()).square().mean().clamp_min(1e-12)
        layer=self.net.get_submodule(TARGET);previous=layer.audit_mode
        modes=['legacy','local_only','global_only']
        if self.net.structure_arm!='lg':modes.append('no_calibration')
        if self.net.structure_arm=='guided':modes.extend(('no_prompt','uniform_prompt','shuffle_prompt'))
        try:
            for mode in modes:
                layer.audit_mode=mode;changed=self.net(degraded).float().clamp(0,1)
                self._interventions.append(dict(task=TASK_NAMES[int(metadata[1][0])],image=str(metadata[0][0]),mode=mode,
                    delta_psnr=float(-10*mse(changed).log10()+10*mse(native).log10()),
                    output_change_rms=float((changed-native).square().mean().sqrt())))
        finally:layer.audit_mode=previous

    def on_validation_epoch_end(self):
        # Same five-family score as the existing studies. Keep migration records
        # visible, but do not mix them into pure-stage window comparisons.
        deltas={};metrics={}
        for task,name in TASK_NAMES.items():
            s=self._validation_stats[task];count=s['count']
            if not count:raise RuntimeError(f'Missing validation task {name}')
            deltas[name]=(s['psnr']-s['base_psnr'])/count
            metrics.update({f'val_psnr_{name}':s['psnr']/count,f'val_ssim_{name}':s['ssim']/count,
                f'val_delta_psnr_{name}':deltas[name],f'val_delta_ssim_{name}':(s['ssim']-s['base_ssim'])/count})
        deltas['denoise']=sum(deltas[f'denoise_{sigma}'] for sigma in (15,25,50))/3
        score=sum(deltas[t] for t in ('denoise','derain','dehaze','deblur','enhance'))/5
        metrics.update(val_score=score,val_macro_delta_psnr=score,val_delta_psnr_denoise=deltas['denoise'])
        metrics.update({key:total/count for key,(total,count) in self._region_stats.items()})
        metrics.update({f'val_{key}':value for key,value in self.net.adapter_diagnostics().items()})
        self.log_dict(metrics,on_epoch=True)
        output=Path(self.hparams.study_configuration['report_directory'])
        record=dict(deltas=deltas,score=score,eligible_for_selection=self.net.replacement_complete,
                    replacement_progress=float(metrics['val_local_replacement_progress']),
                    diagnostics={k:float(v) for k,v in metrics.items() if k.startswith(('val_structure','val_local'))})
        if self.trainer.sanity_checking:
            atomic_json(output/'initial_validation.json',record);return
        epoch=self.current_epoch+1;record['epoch']=epoch
        atomic_json(output/f'validation-{epoch:03d}.json',record)
        if epoch%5==0:
            history={}
            for path in output.glob('validation-*.json'):
                row=json.loads(path.read_text())
                if row['eligible_for_selection']:history[row['epoch']]=row['deltas']
            start=1 if self.net.structure_arm=='control' else (self.hparams.study_configuration['replacement_updates']+383)//384+1
            history={key:value for key,value in history.items() if key>=start}
            event=window_report(history,epoch,start=start)
            if event:
                event['note']='仅比较完全替换后的完整5轮窗口；迁移期逐轮指标另存；无任务门槛，不自动降LR/停训。'
                atomic_json(output/(event['key']+'.json'),event)
                with (output/'reports.log').open('a') as handle:handle.write(render(event))
                print(render(event),flush=True)
            else:print(f'[每5轮报告] epoch{epoch}: eligible records={len(history)}; pure-stage 5-epoch window incomplete.',flush=True)
        if self._interventions:
            summaries=[]
            for task in sorted({r['task'] for r in self._interventions}):
                for mode in sorted({r['mode'] for r in self._interventions}):
                    rows=[r for r in self._interventions if r['task']==task and r['mode']==mode]
                    summaries.append(dict(task=task,mode=mode,count=len(rows),mean_delta_psnr=sum(r['delta_psnr'] for r in rows)/len(rows),
                                          native_better_count=sum(r['delta_psnr']<0 for r in rows)))
            atomic_json(output/f'attention-interventions-{epoch:03d}.json',dict(epoch=epoch,comparisons=self._interventions,summary=summaries,
                note='Positive delta favours intervention. Legacy uses frozen original MDTA with current inputs; not an independently trained baseline. '
                     'Shuffle is a reliance diagnostic, not proof of correct semantic separation.'))
            print('Fusion interventions:',json.dumps(summaries),flush=True)


    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('qurec_main_version')!=1:raise RuntimeError('Wrong QuReC-main version')
        if self.net.structure_arm!='control':
            expected=min(1.,self._optimizer_successful_steps/self.hparams.study_configuration['replacement_updates'])
            if abs(float(checkpoint['state_dict']['net.'+TARGET+'.replacement_progress'])-expected)>1e-6:
                raise RuntimeError('Replacement stage differs from optimizer counters')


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
    class Configured(QuReCExperiment):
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
                    guard_best_checkpoint(callback)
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
