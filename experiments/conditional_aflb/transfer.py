"""Explicit, shared function-fitting initialization; never a training entry point.

Only TRAIN patches fit the complete STUDENT rollout to teacher RGB/stage outputs.
Original para1/para2 are copied as the output interface, not reset to 0/1.
The backbone and copied scales are frozen during fitting. Validation decides
whether migration damage is acceptable, NOT which restoration epoch is best.
Both B/E subsequently receive the same modules with zero conditional output
heads, so the condition-enabled model has the SAME initial function as B.
This is a migration tool, not part of the proposed mechanism or inference.
"""
from collections import defaultdict
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from net.model_original import AdaIR as OriginalAdaIR
from .data import RestorationDataset,EpochSampler
from .model import AdaIR,REPLACEMENT_ARMS
from .runtime import atomic_checkpoint,atomic_json,digest,file_digest

FREQUENCY=('fre1','fre2','fre3')


def is_replacement_key(key):
    return key.startswith(tuple(name+'.' for name in FREQUENCY))


def shared_recipe(cfg):
    # Arm, loss and native marker do not affect the common B-style fit.
    return {k:v for k,v in cfg.items() if k not in ('arm','model_variant','fingerprint','fft_weight')}


def original_state(cfg):
    path=Path(cfg['source_checkpoint'])
    if file_digest(path)!=cfg['source_sha256']:raise RuntimeError('Original source checkpoint content changed')
    payload=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    state=payload.get('state_dict',payload)
    if not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError('Expected original AdaIR tensor state_dict')
    if all(key.startswith('net.') for key in state):state={key[4:]:v for key,v in state.items()}
    return state


def copy_backbone(net,state):
    current=net.state_dict()
    expected={k for k in current if not is_replacement_key(k) and not k.startswith('_conditional_')}
    supplied={k for k in state if not is_replacement_key(k)}
    if expected!=supplied:raise RuntimeError('Source is not the exact original AdaIR backbone')
    for key in expected:
        if current[key].shape!=state[key].shape:raise RuntimeError(f'Backbone shape mismatch: {key}')
        current[key]=state[key]
    net.load_state_dict(current)


def zero_condition_heads(net):
    # Both E branches are enabled, but produce zero increments initially.
    # These are trainable zero *output* layers, not permanently zero encoders.
    with torch.no_grad():
        for name in FREQUENCY:
            block=getattr(net,name)
            block.spatial.condition_qk.weight.zero_()
            block.spectral.condition_coefficients[-1].weight.zero_()
            block.spectral.condition_coefficients[-1].bias.zero_()


def copy_interfaces(net,state):
    """Transfer source channel scales; leave no old FreModule in the student.

Small random payload output avoids a large random perturbation while allowing
learning even when a source scale happens to be zero. This does NOT recover
the source's learned payload and does not guarantee small PSNR loss.
"""
    with torch.no_grad():
        for name in FREQUENCY:
            block=getattr(net,name)
            for target,source in (('skip_scale','para2'),('residual_scale','para1')):
                value=state[name+'.'+source]
                parameter=getattr(block,target)
                if value.numel()!=parameter.numel():raise RuntimeError(f'Scale interface mismatch: {name}/{source}')
                parameter.copy_(value.reshape_as(parameter))
            block.fusion[-1].weight.mul_(.01)
            if block.fusion[-1].bias is not None:block.fusion[-1].bias.zero_()


def module_state(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items() if is_replacement_key(k)}


def apply_modules(net,state):
    current=net.state_dict()
    if set(state)!={k for k in current if is_replacement_key(k)}:
        raise RuntimeError('Shared initialization must contain exactly three complete new modules')
    current.update(state);net.load_state_dict(current)


@torch.inference_mode()
def task_psnr(net,loader,device):
    net.eval();values=defaultdict(list)
    for tasks,image,target in loader:
        prediction=net(image.to(device)).float().clamp(0,1).cpu()
        if not torch.isfinite(prediction).all():raise RuntimeError('Nonfinite migration validation output')
        for task,p,y in zip(tasks,prediction,target):
            values[task].append(-10*math.log10(max(float((p-y).square().mean()),1e-12)))
    return {task:dict(psnr=float(np.mean(rows)),count=len(rows)) for task,rows in values.items()}


def measure(student,loader,device,reference,step):
    result=task_psnr(student,loader,device)
    if result.keys()!=reference.keys() or any(result[k]['count']!=reference[k]['count'] for k in result):
        raise RuntimeError('Initialization validation task/support mismatch')
    delta={k:result[k]['psnr']-reference[k]['psnr'] for k in result}
    row=dict(step=step,tasks=result,delta_psnr=delta,worst_delta=min(delta.values()))
    print('Shared initialization fit:',row,flush=True)
    return row


def fit_batch(student,teacher,image,optimizer,feature_weight=.05,return_parts=False):
    """Student inputs come from its own previous stages, NEVER teacher forcing.

Teacher RGB targets are not clamped: matching only saturated RGB can hide
large out-of-range outputs. Copied interfaces/backbone stay fixed in prepare;
autograd still traverses the frozen student decoder to train earlier modules.
"""
    student.train();teacher.eval()
    captured={};student_outputs={};hooks=[]
    for name in FREQUENCY:
        def capture_teacher(module,inputs,output,name=name):captured[name]=output.detach()
        def capture_student(module,inputs,output,name=name):student_outputs[name]=output
        hooks.append(getattr(teacher,name).register_forward_hook(capture_teacher))
        hooks.append(getattr(student,name).register_forward_hook(capture_student))
    optimizer.zero_grad(set_to_none=True)
    try:
        with torch.no_grad():teacher_rgb=teacher(image).detach()
        student_rgb=student(image)
    finally:
        for hook in hooks:hook.remove()
    if set(captured)!=set(FREQUENCY) or set(student_outputs)!=set(FREQUENCY):
        raise RuntimeError('Both networks must execute all three restoration modules')
    feature=image.new_zeros(())
    for name in FREQUENCY:
        target=captured[name].float();predicted=student_outputs[name].float()
        feature=feature+(predicted-target).abs().mean()/target.abs().mean().clamp_min(1e-3)/3
    rgb=(student_rgb.float()-teacher_rgb.float()).abs().mean()
    loss=rgb+feature_weight*feature
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite shared initialization fitting loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],
                                   float('inf'),error_if_nonfinite=True)
    optimizer.step()
    parts=dict(total=float(loss.detach()),rgb=float(rgb.detach()),normalized_stages=float(feature.detach()))
    return parts if return_parts else parts['total']


def prepare(cfg,records,validation,directory,device,state):
    from .train import rng_state,restore_rng
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    recipe=shared_recipe(cfg);signature=digest(recipe)
    destination=directory/'prepared.ckpt';last=directory/'fit-last.ckpt'
    config_path=directory/'configuration.json'
    if config_path.exists() and json.loads(config_path.read_text())!=recipe:
        raise RuntimeError('Changed shared fitting configuration; use a fresh tag')
    atomic_json(config_path,recipe)
    if destination.exists():
        saved=torch.load(destination,map_location='cpu',weights_only=False)
        if saved['recipe_sha256']!=signature:raise RuntimeError('Changed shared preparation; use a fresh tag')
        if not saved.get('passed'):raise RuntimeError('Unaccepted preparation cannot initialize training')
        return saved['modules_state']
    torch.manual_seed(cfg['seed']);random.seed(cfg['seed']);np.random.seed(cfg['seed'])
    if device.type=='cuda':torch.cuda.manual_seed_all(cfg['seed'])
    teacher=OriginalAdaIR().to(device).eval();teacher.load_state_dict(state);teacher.requires_grad_(False)
    student=AdaIR(arm='unconditioned',max_width=cfg['max_width'],window=cfg['window'],row_chunk=cfg['row_chunk'],
                  activation_checkpoint=cfg['activation_checkpoint']).to(device)
    copy_backbone(student,state);copy_interfaces(student,state);zero_condition_heads(student)
    # Only the active unconditional replacement parameters are fitted.
    for name,p in student.named_parameters():
        p.requires_grad_(p.requires_grad and is_replacement_key(name) and
                         not name.endswith(('skip_scale','residual_scale')))
    optimizer=torch.optim.Adam([p for p in student.parameters() if p.requires_grad],lr=cfg['fit_lr'])
    generator=torch.Generator().manual_seed(cfg['seed'])
    validation_loader=DataLoader(RestorationDataset(validation,cfg['patch_size'],cfg['seed'],False),
                                batch_size=1,num_workers=0,generator=generator)
    if not validation:raise ValueError('No validation samples for initialization gate')
    reference=task_psnr(teacher,validation_loader,device)
    history=[];start=0
    initial=measure(student,validation_loader,device,reference,0)
    history.append(initial);best=initial;best_state=module_state(student)
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        if saved['recipe_sha256']!=signature:raise RuntimeError('Changed fitting resume recipe; use a fresh tag')
        apply_modules(student,saved['modules_state']);optimizer.load_state_dict(saved['optimizer'])
        history,best,best_state,start=saved['history'],saved['best'],saved['best_state'],saved['step']
        restore_rng(saved['rng'],device)
    training=RestorationDataset(records,cfg['patch_size'],cfg['seed'])
    # Sequential bounded passes through shuffled TRAIN-only virtual samples.
    sampler=EpochSampler(training,cfg['seed'],cfg['max_train_samples'])
    loader=DataLoader(training,batch_size=cfg['batch_size'],sampler=sampler,num_workers=0,generator=generator)
    batches=len(loader);iterator=None
    report_path=directory/'report.json'
    for step in range(start,cfg['fit_steps']):
        if best['worst_delta']>=-cfg['fit_tolerance']:break
        if iterator is None or step%batches==0:
            sampler.epoch=step//batches;iterator=iter(loader)
            # Resume at exactly the same sampled batch, not the start of pass.
            if step%batches:
                for _ in range(step%batches):next(iterator)
        _,image,_=next(iterator)
        losses=fit_batch(student,teacher,image.to(device),optimizer,cfg['fit_feature_weight'],return_parts=True)
        completed=step+1
        if completed%32==0:print(f'Shared fit update {completed}/{cfg["fit_steps"]}; '
            f'RGB={losses["rgb"]:.6f}; stages={losses["normalized_stages"]:.6f}; total={losses["total"]:.6f}',flush=True)
        if completed%cfg['fit_every']==0 or completed==cfg['fit_steps']:
            row=measure(student,validation_loader,device,reference,completed);row['last_fit_losses']=losses;history.append(row)
            if row['worst_delta']>best['worst_delta']:best,best_state=row,module_state(student)
            atomic_checkpoint(last,dict(recipe_sha256=signature,step=completed,modules_state=module_state(student),
                optimizer=optimizer.state_dict(),history=history,best=best,best_state=best_state,rng=rng_state(device)))
            atomic_json(report_path,dict(recipe_sha256=signature,source=reference,initial=initial,best=best,history=history,
                fit_updates=completed,tolerance=cfg['fit_tolerance'],formal_training_started=False))
    passed=best['worst_delta']>=-cfg['fit_tolerance']
    report=dict(recipe_sha256=signature,source=reference,initial=initial,best=best,history=history,
        tolerance=cfg['fit_tolerance'],passed=passed,selected_step=best['step'],
        note='TRAIN-only full STUDENT rollout matching teacher RGB+stage outputs; copied scales frozen only during fitting. Crop holdout checks every task, not official test or mechanism evidence. Teacher is discarded before formal training.')
    atomic_json(report_path,report)
    if not passed:
        raise RuntimeError(f'Shared fitting reached its bound without passing all task initialization gates. '
                           f'Formal training NOT started; inspect {report_path}. Do not silently loosen tolerance.')
    atomic_checkpoint(destination,dict(recipe_sha256=signature,passed=True,modules_state=best_state,report=report))
    return best_state


def initialize(net,cfg,records,validation,directory,device):
    state=original_state(cfg)
    if cfg['arm'] not in REPLACEMENT_ARMS:
        # Explicit original/mask-control comparison, with original tensor shapes.
        current=net.state_dict();expected={k for k in current if not k.startswith('_conditional_')}
        if set(state)!=expected:raise RuntimeError('Expected exact original AdaIR checkpoint')
        current.update(state);net.load_state_dict(current);return
    copy_backbone(net,state)
    if 'accepted_preparation' in cfg:
        from .accept_preparation import load_for_training
        shared=load_for_training(cfg,state,directory)
        print('Using explicitly accepted shared fit:',cfg['accepted_preparation'],
              '; original threshold NOT passed; no fitting rerun.',flush=True)
    else:
        shared=prepare(cfg,records,validation,directory,device,state)
    apply_modules(net,shared)
    # Native arm marker and requires_grad switches remain those of B/C/D/E/F.
    zero_condition_heads(net)
