"""Full fre3 interaction replacement with a finite migration bridge."""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.structure_matching.train import StructureExperiment
from experiments.training_reports import window_report,render
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import TARGET
from .runtime import register,VARIANTS,source_digest,training_data_digest


def guard_best_checkpoint(callback):
    """Keep the normal score; only pure-architecture snapshots are eligible."""
    previous=callback.on_validation_end
    def save_when_replaced(trainer,module):
        if module.net.replacement_complete:
            previous(trainer,module)
    callback.on_validation_end=save_when_replaced


class FusionExperiment(StructureExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.save_hyperparameters(dict(star_fusion_version=1,loss='final_L1_only',lr_schedule='constant_peak',
            best_selection_stage='pure replacement only; original arm eligible throughout'))
        self.net.set_replacement_progress(0.)

    def _record_optimizer_update(self,optimizer,args,kwargs):
        super()._record_optimizer_update(optimizer,args,kwargs)
        updates=self.hparams.study_configuration['replacement_updates']
        self.net.set_replacement_progress(min(1.,self._optimizer_successful_steps/updates))

    def training_step(self,batch,batch_idx):
        _,degraded,clean=batch
        restored,stats=self.net(degraded,return_aux=True)
        loss=F.l1_loss(restored.float(),clean.float())
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(clean))
        values=dict(train_l1=loss,train_fusion_correction_rms=loss.detach().new_zeros(()),
                    train_fusion_relative_change=loss.detach().new_zeros(()))
        if stats is not None:
            values.update(train_fusion_correction_rms=stats['correction_rms'],train_fusion_relative_change=stats['relative_change'])
        values['train_replacement_progress']=self.net.adapter_diagnostics()['local_replacement_progress']
        self.log_dict(values,on_step=False,on_epoch=True,batch_size=len(clean))
        return loss

    def on_train_epoch_start(self):
        self._configure_cart_trainability()
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)
        print(f'Star-fusion {self.net.structure_arm}; epoch {self.current_epoch+1}; '
              f'pure replacement={self.net.replacement_complete}; decoder+latent+frequency; L1; constant LR.',flush=True)

    def on_before_optimizer_step(self,optimizer):
        super().on_before_optimizer_step(optimizer)
        def norm(prefix):
            values=[p.grad.detach().float().square().sum() for name,p in self.net.named_parameters()
                    if name.startswith(prefix) and p.grad is not None]
            return torch.stack(values).sum().sqrt() if values else self.net.output.weight.new_zeros(())
        values=dict(grad_fusion_new_l2=norm(TARGET+'.replacement.'),
                    grad_fusion_shared_projection_l2=norm(TARGET+'.proj.'))
        if self.net.structure_arm=='star':
            for label,suffix in [('frequency','fft_FSAS'),('spatial_gate','spatial.'),('channel_modulation','plain_channel.')]:
                values[f'grad_fusion_{label}_l2']=norm(TARGET+'.replacement.'+suffix)
        self.log_dict(values,on_step=False,on_epoch=True,batch_size=8)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._interventions=[];self._audit_indices=set()
        loader=getattr(self.trainer,'val_dataloaders',None)
        if loader is not None:
            dataset=loader.dataset
            for task in range(4):
                indices=[i for i,s in enumerate(dataset.sample_ids) if s['de_type']==task]
                indices.sort(key=lambda i:hashlib.sha256(f"star-fusion:{dataset.sample_ids[i]['clean_id']}".encode()).digest())
                self._audit_indices.update(indices[:self.hparams.study_configuration['audit_per_task']])

    def validation_step(self,batch,batch_idx):
        captured={}
        def capture(module,args,output):captured['native']=(output[0] if isinstance(output,tuple) else output).detach()
        handle=self.net.register_forward_hook(capture)
        try:super().validation_step(batch,batch_idx)
        finally:handle.remove()
        if (self.trainer.sanity_checking or (self.current_epoch+1)%5 or batch_idx not in self._audit_indices
                or self.net.structure_arm=='original' or not self.net.replacement_complete):return
        metadata,degraded,clean=batch
        native=captured['native'].float().clamp(0,1)
        mse=lambda value:(value-clean.float()).square().mean().clamp_min(1e-12)
        base=-10*mse(native).log10()
        layer=self.net.get_submodule(TARGET);previous=layer.audit_mode
        modes=('original','shuffle_low','identity_frequency') if self.net.structure_arm=='star' else ('original','shuffle_low')
        try:
            for mode in modes:
                layer.audit_mode=mode
                changed=self.net(degraded).float().clamp(0,1)
                self._interventions.append(dict(task=TASK_NAMES[int(metadata[1][0])],image=str(metadata[0][0]),mode=mode,
                    delta_psnr=float(-10*mse(changed).log10()-base),output_change_rms=float((changed-native).square().mean().sqrt())))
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
            start=min(history) if history else epoch+1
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
            atomic_json(output/f'fusion-interventions-{epoch:03d}.json',dict(epoch=epoch,comparisons=self._interventions,summary=summaries,
                note='Positive delta favours intervention. Original uses frozen old gates with current inputs/projection, not a separately trained baseline. '
                     'Shuffle is a reliance diagnostic, not proof of correct semantic separation.'))
            print('Fusion interventions:',json.dumps(summaries),flush=True)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('star_fusion_version')!=1:raise RuntimeError('Wrong fusion version')
        if self.net.structure_arm!='original':
            expected=min(1.,self._optimizer_successful_steps/self.hparams.study_configuration['replacement_updates'])
            if abs(float(checkpoint['state_dict']['net.'+TARGET+'.replacement_progress'])-expected)>1e-6:
                raise RuntimeError('Replacement stage differs from optimizer counters')


def main():
    import train_experiment as shared
    from experiments.structure_matching import train as parent
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    bindings={key:getattr(parent,key) for key in ('register','VARIANTS','source_digest','training_data_digest','StructureExperiment')}
    saved={key:getattr(shared,key) for key in ('build_parser','AdaIRExperiment','AdaIRTrainDataset','CompactCheckpointResume')}
    trainer=shared.pl.Trainer
    class MigrationTrainer(trainer):
        def __init__(self,*args,**kwargs):
            for callback in kwargs.get('callbacks',[]):
                if getattr(callback,'monitor',None)=='val_score':guard_best_checkpoint(callback)
            super().__init__(*args,**kwargs)
    parent.register=register;parent.VARIANTS=VARIANTS;parent.source_digest=source_digest
    parent.training_data_digest=training_data_digest;parent.StructureExperiment=FusionExperiment
    shared.CompactCheckpointResume=BalancedCheckpointResume;shared.pl.Trainer=MigrationTrainer
    try:parent.main()
    finally:
        for key,value in bindings.items():setattr(parent,key,value)
        for key,value in saved.items():setattr(shared,key,value)
        shared.pl.Trainer=trainer


if __name__=='__main__':main()
