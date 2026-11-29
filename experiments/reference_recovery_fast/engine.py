"""Reuse the main backward; inject capped routing-only auxiliary gradients.

BF16 scaling must occur BEFORE the auxiliary backward to preserve its rounding.
The raw auxiliary pass measures the same norm as v2; a scaled replay replaces
v2's final auxiliary branch traversal. Model/optimizer parameter order is intact.
"""
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from experiments.reference_recovery.train import ReferenceExperiment
from experiments.reference_recovery.model import TARGET
from experiments.reference_recovery.operators import mirror_teacher


def vector_norm(values,reference):
    squares=[g.detach().float().square().sum() for g in values if g is not None]
    return torch.stack(squares).sum().sqrt() if squares else reference.new_zeros(())


class FastReferenceExperiment(ReferenceExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._fast_pending=None

    def _divisor(self):
        trainer=self._trainer
        accumulation=int(trainer.accumulate_grad_batches) if trainer is not None else 4
        if accumulation!=4:raise RuntimeError('Fast continuation pins gradient accumulation to four')
        if trainer is not None and getattr(trainer,'num_devices',1)!=1:
            raise RuntimeError('Fast auxiliary injection is currently validated for one device')
        return accumulation

    def training_step(self,batch,batch_idx):
        if self._fast_pending is not None:raise RuntimeError('Previous backward did not finish')
        metadata,degraded,clean=batch
        restored,cache=self.net(degraded,return_aux=True)
        reconstruction=F.l1_loss(restored.float(),clean.float())
        pending=dict(reconstruction=reconstruction.detach(),batch_size=len(clean),
                     divisor=self._divisor(),cache=None,handle=None)
        selected=metadata[1].to(degraded.device)<=3
        if cache is not None:
            pending['self_probability']=cache['self_probability']
            pending['relative_change']=cache['relative_change']
            if self.net.structure_arm=='contribution' and selected.any():
                pending['cache']={k:v.detach() for k,v in cache.items()}
                pending['selected']=selected
                pending['parameters']=self.net.routing_parameters()
                def capture(gradient):
                    if 'derivative' in pending:raise RuntimeError('Attention derivative captured twice')
                    # Lightning divides the ordinary loss by accumulation.
                    pending['derivative']=gradient.detach()*pending['divisor']
                    return gradient
                pending['handle']=cache['attention'].register_hook(capture)
        self._fast_pending=pending
        return reconstruction

    def on_before_backward(self,loss):
        pending=self._fast_pending
        if pending is None:raise RuntimeError('Missing training-step context')
        if pending['cache'] is not None:
            # Lightning zero_grad happens after training_step, before this hook.
            pending['previous_grads']=[p.grad.detach().clone() if p.grad is not None else None
                                       for p in pending['parameters']]

    def on_after_backward(self):
        pending=self._fast_pending
        if pending is None:raise RuntimeError('Missing pending backward')
        reconstruction=pending['reconstruction'];auxiliary=reconstruction.new_zeros(())
        weight=reconstruction.new_zeros(());rec_norm=weight;aux_norm=weight
        try:
            if pending['handle'] is not None:pending['handle'].remove()
            if pending['cache'] is not None:
                if 'derivative' not in pending:raise RuntimeError('Main backward did not reach reference weights')
                cache=pending['cache'];params=pending['parameters'];divisor=pending['divisor']
                rec_grads=[]
                for p,previous in zip(params,pending['previous_grads']):
                    current=torch.zeros_like(p) if p.grad is None else p.grad.detach()
                    rec_grads.append((current if previous is None else current-previous)*divisor)
                cfg=self.hparams.study_configuration
                target,valid=mirror_teacher(cache['attention'],pending['derivative'],cfg['teacher_step'])
                valid=valid&pending['selected'][:,None,None]
                if valid.any():
                    plugin=getattr(self._trainer,'precision_plugin',None)
                    context=plugin.forward_context() if plugin is not None else nullcontext()
                    with torch.enable_grad(),context:
                        layer=self.net.get_submodule(TARGET)
                        logits=layer.scores(cache['x'],cache['tone'],cache['value'])
                        auxiliary=F.kl_div(logits.log_softmax(1),target,reduction='none').sum(1)[valid].mean()
                        raw=torch.autograd.grad(auxiliary,params,retain_graph=True,allow_unused=True)
                        rec_norm=vector_norm(rec_grads,reconstruction)
                        aux_norm=vector_norm(raw,reconstruction)
                        weight=torch.minimum(rec_norm*cfg['gradient_cap']/aux_norm.clamp_min(1e-20),
                                             rec_norm.new_tensor(cfg['contribution_weight']))
                        weight=torch.where((rec_norm>0)&(aux_norm>0),weight,torch.zeros_like(weight)).detach()
                        # Replay the scalar inside autograd, matching v2 BF16
                        # rounding instead of scaling a previously rounded grad.
                        scaled=torch.autograd.grad(auxiliary*(weight/divisor),params,allow_unused=True)
                    for p,g in zip(params,scaled):
                        if g is not None:
                            if p.grad is None:p.grad=g.detach().clone()
                            else:p.grad.add_(g.detach())
            loss=reconstruction+weight*auxiliary.detach()
            self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=pending['batch_size'])
            diagnostics=dict(train_l1=reconstruction,train_contribution_kl=auxiliary.detach(),
                train_contribution_weight=weight,train_routing_reconstruction_grad_norm=rec_norm,
                train_routing_auxiliary_grad_norm=aux_norm,
                train_aux_to_reconstruction=weight*aux_norm/rec_norm.clamp_min(1e-20))
            if 'self_probability' in pending:
                diagnostics.update(train_reference_self_probability=pending['self_probability'],
                                   train_reference_relative_change=pending['relative_change'])
            self.log_dict(diagnostics,on_step=False,on_epoch=True,batch_size=pending['batch_size'])
        finally:self._fast_pending=None

    def on_save_checkpoint(self,checkpoint):
        if self._fast_pending is not None:raise RuntimeError('Cannot save during unfinished gradient injection')
        super().on_save_checkpoint(checkpoint)
        cfg=self.hparams.study_configuration
        if 'fast_continuation' in cfg:
            checkpoint['fast_reference_execution']=cfg['fast_continuation']

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        cfg=self.hparams.study_configuration
        if 'fast_continuation' in cfg:
            if checkpoint.get('fast_reference_execution')!=cfg['fast_continuation']:
                raise RuntimeError('Fast runtime provenance changed')
