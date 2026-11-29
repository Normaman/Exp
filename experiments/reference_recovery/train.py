"""First-order reconstruction contribution targets; bounded routing-only gradients."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.structure_matching.train import StructureExperiment
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import TARGET
from .operators import mirror_teacher,capped_weight
from .runtime import register,VARIANTS,source_digest,training_data_digest


@contextmanager
def intervention(model,mode):
    layer=model.get_submodule(TARGET);old=layer.audit_mode
    layer.audit_mode=mode
    try:yield
    finally:layer.audit_mode=old


class ReferenceExperiment(StructureExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.save_hyperparameters(dict(reference_recovery_version=2,
            loss='final_L1_plus_capped_first_order_contribution' if self.net.structure_arm=='contribution' else 'final_L1_only'))
        cfg=self.hparams.study_configuration
        self.net.set_reference_progress(0.,cfg['mix_strength'])

    def _record_optimizer_update(self,optimizer,args,kwargs):
        super()._record_optimizer_update(optimizer,args,kwargs)
        cfg=self.hparams.study_configuration
        self.net.set_reference_progress(min(1.,self._optimizer_successful_steps/cfg['mix_updates']))

    def training_step(self,batch,batch_idx):
        metadata,degraded,clean=batch
        restored,cache=self.net(degraded,return_aux=True)
        reconstruction=F.l1_loss(restored.float(),clean.float())
        auxiliary=reconstruction.new_zeros(());weight=auxiliary.detach()
        rec_norm,aux_norm=weight,weight
        cfg=self.hparams.study_configuration
        ids=metadata[1].to(degraded.device);selected=ids<=3
        if self.net.structure_arm=='contribution' and cache is not None and selected.any():
            attention=cache['attention']
            # Actual reconstruction -> attention derivative. Detach the target;
            # no second derivatives and no teacher network/clean input branch.
            derivative=torch.autograd.grad(reconstruction,attention,retain_graph=True)[0]
            target,valid=mirror_teacher(attention,derivative,cfg['teacher_step'])
            valid=valid&selected[:,None,None]
            if valid.any():
                layer=self.net.get_submodule(TARGET)
                detached_logits=layer.scores(cache['x'],cache['tone'],cache['value'])
                divergence=F.kl_div(detached_logits.log_softmax(1),target,reduction='none').sum(1)
                auxiliary=divergence[valid].mean()
                params=self.net.routing_parameters()
                # Routing reaches restoration only through A. Reuse dL/dA to
                # avoid a second traversal of the downstream decoder.
                rec_grads=torch.autograd.grad(attention,params,grad_outputs=derivative.detach(),
                                               retain_graph=True,allow_unused=True)
                weight,rec_norm,aux_norm=capped_weight(reconstruction,auxiliary,params,
                    cfg['contribution_weight'],cfg['gradient_cap'],rec_grads)
        loss=reconstruction+weight*auxiliary
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(clean))
        diagnostics=dict(train_l1=reconstruction,train_contribution_kl=auxiliary,
            train_contribution_weight=weight,train_routing_reconstruction_grad_norm=rec_norm,
            train_routing_auxiliary_grad_norm=aux_norm,
            train_aux_to_reconstruction=(weight*aux_norm/rec_norm.clamp_min(1e-20)))
        if cache is not None:
            diagnostics.update(train_reference_self_probability=cache['self_probability'],
                               train_reference_relative_change=cache['relative_change'])
        self.log_dict(diagnostics,on_step=False,on_epoch=True,batch_size=len(clean))
        return loss

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        print('Direct reference aggregation; scheduled mix; no learnable residual gamma.',flush=True)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start();self._intervention_rows=[];self._audited_tasks=set()
        self._audit_indices=None
        loader=getattr(self.trainer,'val_dataloaders',None)
        if loader is not None:
            dataset=loader.dataset
            selected=[]
            for task in range(4):
                indices=[i for i,s in enumerate(dataset.sample_ids) if s['de_type']==task]
                indices.sort(key=lambda i:hashlib.sha256(
                    f"20261027:{dataset.sample_ids[i]['clean_id']}".encode()).digest())
                selected.extend(indices[:self.hparams.study_configuration['audit_per_task']])
            self._audit_indices=set(selected)

    def validation_step(self,batch,batch_idx):
        metadata,degraded,clean=batch
        # Reuse native output from ordinary validation, avoiding an extra pass.
        captured={}
        def capture(module,args,output):captured['restored']=output[0].detach() if isinstance(output,tuple) else output.detach()
        handle=self.net.register_forward_hook(capture)
        try:super().validation_step(batch,batch_idx)
        finally:handle.remove()
        if self.trainer.sanity_checking or (self.current_epoch+1)%5 or self.net.structure_arm=='control':return
        task=int(metadata[1][0])
        if task>3:return
        if self._audit_indices is not None:
            if batch_idx not in self._audit_indices:return
        elif task in self._audited_tasks:return
        self._audited_tasks.add(task)
        native=captured['restored'].float().clamp(0,1)
        base=-10*(native-clean.float()).square().mean().clamp_min(1e-12).log10()
        for mode in ('bypass','uniform','shuffle'):
            with intervention(self.net,mode):changed=self.net(degraded).float().clamp(0,1)
            score=-10*(changed-clean.float()).square().mean().clamp_min(1e-12).log10()
            self._intervention_rows.append(dict(task=TASK_NAMES[task],image=str(metadata[0][0]),mode=mode,
                delta_psnr=float(score-base),output_change_rms=float((changed-native).square().mean().sqrt())))

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if self._intervention_rows:
            output=Path(self.hparams.study_configuration['report_directory'])
            atomic_json(output/f'reference-interventions-{self.current_epoch+1:03d}.json',
                dict(epoch=self.current_epoch+1,samples='fixed hash-random validation samples per rain/noise condition',
                     comparisons=self._intervention_rows,note='Reliance diagnostic only; native output selects best.'))
            print('Reference interventions:',json.dumps(self._intervention_rows),flush=True)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('reference_recovery_version')!=2:
            raise RuntimeError('Wrong reference recovery version')
        cfg=self.hparams.study_configuration
        if self.net.structure_arm!='control':
            saved=checkpoint['state_dict']['net.'+TARGET+'.mix_progress']
            expected=min(1.,self._optimizer_successful_steps/cfg['mix_updates'])
            if abs(float(saved)-expected)>1e-6:raise RuntimeError('Reference schedule differs from optimizer counters')
            maximum=checkpoint['state_dict']['net.'+TARGET+'.max_mix']
            if abs(float(maximum)-cfg['mix_strength'])>1e-6:raise RuntimeError('Reference mix strength changed')


def main():
    # Reuse the pinned data/CLI/checkpoint harness, without editing v1 files.
    from experiments.structure_matching import train as parent
    bindings={k:getattr(parent,k) for k in ('register','VARIANTS','source_digest','training_data_digest','StructureExperiment')}
    parent.register=register;parent.VARIANTS=VARIANTS;parent.source_digest=source_digest
    parent.training_data_digest=training_data_digest;parent.StructureExperiment=ReferenceExperiment
    try:parent.main()
    finally:
        for k,v in bindings.items():setattr(parent,k,v)


if __name__=='__main__':main()
