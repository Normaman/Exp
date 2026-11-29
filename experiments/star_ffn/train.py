"""Official-weight single-FFN transfer, reconstruction L1 only."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from experiments.structure_matching.train import StructureExperiment
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import TARGET
from .runtime import register, VARIANTS, source_digest, training_data_digest


class StarExperiment(StructureExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.save_hyperparameters(dict(star_ffn_version=1,loss='final_L1_only',lr_schedule='constant_peak'))

    def training_step(self,batch,batch_idx):
        _,degraded,clean = batch
        restored,stats = self.net(degraded,return_aux=True)
        loss = F.l1_loss(restored.float(),clean.float())
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(clean))
        self.log_dict(dict(train_l1=loss,train_star_correction_rms=stats['correction_rms'],
            train_star_relative_change=stats['relative_change']),on_step=False,on_epoch=True,batch_size=len(clean))
        return loss

    def on_train_epoch_start(self):
        self._configure_cart_trainability()
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)
        print(f'Star-FFN {self.net.structure_arm}; epoch {self.current_epoch+1}; '
              'one decoder FFN replaced; L1 only; decoder+latent+frequency; constant peak LR.',flush=True)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._interventions=[]
        self._audit_indices=set()
        loader=getattr(self.trainer,'val_dataloaders',None)
        if loader is not None:
            dataset=loader.dataset
            for task in range(4):
                indices=[i for i,s in enumerate(dataset.sample_ids) if s['de_type']==task]
                indices.sort(key=lambda i:hashlib.sha256(
                    f"star-ffn:{dataset.sample_ids[i]['clean_id']}".encode()).digest())
                self._audit_indices.update(indices[:self.hparams.study_configuration['audit_per_task']])

    def validation_step(self,batch,batch_idx):
        captured={}
        def capture(module,args,output):
            captured['native']=(output[0] if isinstance(output,tuple) else output).detach()
        handle=self.net.register_forward_hook(capture)
        try:super().validation_step(batch,batch_idx)
        finally:handle.remove()
        if self.trainer.sanity_checking or (self.current_epoch+1)%5 or batch_idx not in self._audit_indices:
            return
        metadata,degraded,clean=batch
        native=captured['native'].float().clamp(0,1)
        layer=self.net.get_submodule(TARGET);previous=layer.audit_mode
        try:
            layer.audit_mode='bypass'
            changed=self.net(degraded).float().clamp(0,1)
        finally:layer.audit_mode=previous
        mse=lambda prediction:(prediction-clean.float()).square().mean().clamp_min(1e-12)
        self._interventions.append(dict(task=TASK_NAMES[int(metadata[1][0])],image=str(metadata[0][0]),
            delta_psnr=float(-10*mse(changed).log10()+10*mse(native).log10()),
            output_change_rms=float((changed-native).square().mean().sqrt())))

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if self._interventions:
            summaries=[]
            for task in sorted({r['task'] for r in self._interventions}):
                rows=[r for r in self._interventions if r['task']==task]
                summaries.append(dict(task=task,count=len(rows),mean_delta_psnr=sum(r['delta_psnr'] for r in rows)/len(rows),
                    native_better_count=sum(r['delta_psnr']<0 for r in rows)))
            atomic_json(Path(self.hparams.study_configuration['report_directory'])/f'filter-bypass-{self.current_epoch+1:03d}.json',
                dict(epoch=self.current_epoch+1,comparisons=self._interventions,summary=summaries,
                     note='Bypass only the learned filter, keep the trained GDFN; positive delta favours bypass. Diagnostic, not selection.'))
            print('Filter bypass:',json.dumps(summaries),flush=True)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('star_ffn_version')!=1:
            raise RuntimeError('Wrong Star-FFN version')


def main():
    import train_experiment as shared
    from experiments.structure_matching import train as parent
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    bindings={key:getattr(parent,key) for key in ('register','VARIANTS','source_digest','training_data_digest','StructureExperiment')}
    shared_bindings={key:getattr(shared,key) for key in ('build_parser','AdaIRExperiment','AdaIRTrainDataset','CompactCheckpointResume')}
    trainer=shared.pl.Trainer
    parent.register=register;parent.VARIANTS=VARIANTS;parent.source_digest=source_digest
    parent.training_data_digest=training_data_digest;parent.StructureExperiment=StarExperiment
    shared.CompactCheckpointResume=BalancedCheckpointResume
    try:parent.main()
    finally:
        for key,value in bindings.items():setattr(parent,key,value)
        for key,value in shared_bindings.items():setattr(shared,key,value)
        shared.pl.Trainer=trainer


if __name__=='__main__':main()
