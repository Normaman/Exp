"""Single-GPU matched A--F training. Never imported to launch."""
from collections import defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import RestorationDataset,EpochSampler,family
from .model import AdaIR
from .losses import reconstruction_loss
from .metrics import region_statistics
from .runtime import atomic_checkpoint,atomic_json,check_configuration,native_checkpoint


def learning_rate(cfg,step,steps_per_epoch):
    total=cfg['epochs']*steps_per_epoch;warmup=cfg['warmup_epochs']*steps_per_epoch
    if warmup and step<warmup:
        return cfg['lr']*(.1+.9*(step+1)/warmup)
    if cfg['schedule']=='constant':return cfg['lr']
    progress=min(1.,max(0.,(step-warmup)/max(1,total-warmup-1)))
    return cfg['min_lr']+(cfg['lr']-cfg['min_lr'])*(1+math.cos(math.pi*progress))/2


def amp_context(device,precision):
    return torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' and precision=='bf16-mixed' else nullcontext()


def train_epoch(net,loader,optimizer,cfg,device,completed_updates, *, progress=None):
    net.train();optimizer.zero_grad(set_to_none=True)
    batch_size,accumulate=cfg['batch_size'],cfg['accumulate']
    steps=math.ceil(len(loader.sampler)/(batch_size*accumulate))
    totals=defaultdict(float);seen=0;started=time.monotonic()
    for index,(_,image,target) in enumerate(loader):
        image,target=image.to(device,non_blocking=True),target.to(device,non_blocking=True)
        group_start=(index//accumulate)*batch_size*accumulate
        group_samples=min(batch_size*accumulate,len(loader.sampler)-group_start)
        with amp_context(device,cfg['precision']):
            prediction=net(image)
            loss,parts=reconstruction_loss(prediction,target,cfg['fft_weight'],cfg['fft_reference_size'])
        (loss*len(image)/group_samples).backward()
        seen+=len(image)
        for name,value in dict(total=loss,**parts).items():totals[name]+=float(value.detach())*len(image)
        if (index+1)%accumulate==0 or index+1==len(loader):
            # Adam/bf16 has no skipped GradScaler steps; fail before update on
            # ANY nonfinite gradient rather than writing a misleading epoch.
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],
                cfg['clip_grad'] or float('inf'),error_if_nonfinite=True)
            lr=learning_rate(cfg,completed_updates,steps)
            for group in optimizer.param_groups:group['lr']=lr*group.get('lr_scale',1.)
            optimizer.step();optimizer.zero_grad(set_to_none=True);completed_updates+=1
        if progress is not None:
            progress.set_postfix(
                update=completed_updates, L1=f'{totals["pixel"]/seen:.6f}',
                lr=f'{optimizer.param_groups[0]["lr"]:.3g}', refresh=False,
            )
            progress.update()
        elif (index+1)%100==0 or index+1==len(loader):
            elapsed=time.monotonic()-started
            print(f'  batch {index+1}/{len(loader)}; update {completed_updates}; '
                  f'L1={totals["pixel"]/seen:.6f}; total={totals["total"]/seen:.6f}; '
                  f'lr={optimizer.param_groups[0]["lr"]:.3g}; elapsed={elapsed/60:.1f}min; '
                  f'ETA={elapsed/(index+1)*(len(loader)-index-1)/60:.1f}min',flush=True)
    return completed_updates,{key:value/seen for key,value in totals.items()}


@torch.inference_mode()
def validate(net,loader,device,audit_per_task=0):
    from skimage.metrics import structural_similarity
    net.eval();rows=defaultdict(list);regions={};interventions=[];audited=defaultdict(int)
    for batch_index,(tasks,image,target) in enumerate(loader):
        # Fixed FP32 RGB crop validation, not test-set model selection.
        observed=image.to(device)
        prediction=net(observed).float().clamp(0,1).cpu()
        for task,p,y in zip(tasks,prediction,target):
            mse=float((p-y).square().mean())
            psnr=-10*math.log10(max(mse,1e-12))
            ssim=float(structural_similarity(p.permute(1,2,0).numpy(),y.permute(1,2,0).numpy(),
                                              data_range=1.,channel_axis=-1))
            if not math.isfinite(psnr+ssim):raise RuntimeError('Nonfinite validation metric')
            rows[task].append((psnr,ssim))
        if len(tasks)!=1:raise ValueError('Diagnostic validation requires batch1')
        task=tasks[0]
        if family(task) in ('denoise','derain'):
            for name,values in region_statistics(prediction,target,image,task).items():
                entry=regions.setdefault(task,{}).setdefault(name,dict(error_sum=0.,images=0,pixels=0))
                for key,value in values.items():entry[key]+=value
            condition_enabled=getattr(net,'arm',None) in ('spatial','spectral','joint','joint_fft')
            if condition_enabled and audited[task]<audit_per_task:
                audited[task]+=1
                baseline=rows[task][-1][0]
                try:
                    for mode in ('no_condition','shuffle_condition'):
                        net.set_intervention(mode)
                        changed=net(observed).float().clamp(0,1).cpu()
                        mse=float((changed-target).square().mean())
                        delta=-10*math.log10(max(mse,1e-12))-baseline
                        interventions.append(dict(task=task,validation_index=batch_index,mode=mode,
                            delta_psnr=delta,output_change_rms=float((changed-prediction).square().mean().sqrt())))
                finally:net.set_intervention('native')
    tasks={task:dict(psnr=float(np.mean([r[0] for r in values])),
                    ssim=float(np.mean([r[1] for r in values])),count=len(values)) for task,values in rows.items()}
    families=defaultdict(list)
    for task,row in tasks.items():families[family(task)].append(row['psnr'])
    macro=float(np.mean([np.mean(values) for values in families.values()]))
    diagnostics={task:{name:dict(mse=stats['error_sum']/stats['images'],images=stats['images'],pixels=stats['pixels'])
                       for name,stats in values.items()} for task,values in regions.items()}
    return dict(tasks=tasks,family_psnr={k:float(np.mean(v)) for k,v in families.items()},macro_psnr=macro,
                regions=diagnostics,condition_interventions=interventions,
                diagnostic_note='GT region proxies on training-side fixed crops; not semantic confidence or test metrics')


def rng_state(device):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)


def restore_rng(state,device):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if device.type=='cuda':torch.cuda.set_rng_state(state['cuda'],device)


def optimizer_groups(net,cfg):
    if 'source_checkpoint' not in cfg:return [p for p in net.parameters() if p.requires_grad]
    groups=[]
    for replacement,rate in ((False,cfg['backbone_lr']),(True,cfg['new_module_lr'])):
        parameters=[p for n,p in net.named_parameters() if p.requires_grad and
            (n.startswith(('fre1.','fre2.','fre3.'))==replacement)]
        if parameters:groups.append(dict(params=parameters,lr=rate,lr_scale=rate/cfg['lr'],
                                        name='restoration_modules' if replacement else 'backbone'))
    return groups


def run(cfg,records,validation,directory,device,resume=False,until_epoch=None):
    check_configuration(cfg);directory=Path(directory)
    config_path=directory/'configuration.json';last=directory/'last.ckpt'
    if config_path.exists() and json.loads(config_path.read_text())!=cfg:
        raise RuntimeError(f'Changed recipe: {directory}; use a fresh tag')
    if last.exists() and not resume:raise RuntimeError(f'Checkpoint exists; pass --resume: {last}')
    end=cfg['epochs'] if until_epoch is None else until_epoch
    if not 1<=end<=cfg['epochs']:raise ValueError('Execution boundary must be within total epoch horizon')
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if device.type=='cuda':
        torch.cuda.set_device(device);torch.cuda.manual_seed_all(cfg['seed'])
        if cfg['precision']=='bf16-mixed' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('GPU does not support bf16; use --precision32-true')
    # Avoid arm-dependent RNG consumption in worker-base seeding.
    generator=torch.Generator().manual_seed(cfg['seed'])
    training=RestorationDataset(records,cfg['patch_size'],cfg['seed'])
    sampler=EpochSampler(training,cfg['seed'],cfg['max_train_samples'])
    if len(sampler)!=cfg['draws_per_epoch']:raise RuntimeError('Training inventory/draw count changed')
    loader=DataLoader(training,batch_size=cfg['batch_size'],sampler=sampler,num_workers=cfg['num_workers'],
        pin_memory=device.type=='cuda',persistent_workers=cfg['num_workers']>0,drop_last=False,generator=generator)
    val_loader=(DataLoader(RestorationDataset(validation,cfg['patch_size'],cfg['seed'],False),
        batch_size=1,num_workers=cfg['num_workers'],pin_memory=device.type=='cuda',generator=generator) if validation else None)
    net=AdaIR(arm=cfg['arm'],max_width=cfg['max_width'],window=cfg['window'],row_chunk=cfg['row_chunk'],
              activation_checkpoint=cfg['activation_checkpoint']).to(device)
    if not last.exists() and 'source_checkpoint' in cfg:
        from .transfer import initialize
        initialize(net,cfg,records,validation,directory.parent/'preparation',device)
        # Preparation consumes RNG; formal augmentation/model randomness starts
        # from the same seed for each arm, independently of cache reuse.
        random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
        if device.type=='cuda':torch.cuda.manual_seed_all(cfg['seed'])
    optimizer_cls=torch.optim.Adam if cfg['optimizer']=='adam' else torch.optim.AdamW
    optimizer=optimizer_cls(optimizer_groups(net,cfg),lr=cfg['lr'],
                            betas=(.9,.999),weight_decay=cfg['weight_decay'])
    start,updates,best,history=0,0,None,[]
    if last.exists():
        payload,saved=native_checkpoint(last)
        if saved!=cfg:raise RuntimeError('Resume configuration differs')
        net.load_state_dict(payload['state_dict']);optimizer.load_state_dict(payload['optimizer'])
        start,updates,best,history=payload['completed_epochs'],payload['successful_updates'],payload['best_score'],payload['history']
        restore_rng(payload['rng'],device)
    if start>end:raise ValueError('Execution boundary is behind the saved checkpoint; nothing was rolled back')
    atomic_json(config_path,cfg);atomic_json(directory/'parameters.json',net.parameter_summary())
    if start==0 and val_loader is not None:
        # Epoch-zero initialization is separate from post-update best selection.
        initial=validate(net,val_loader,device)
        atomic_json(directory/'initial_validation.json',initial)
        print('Formal initialization:',json.dumps(initial,ensure_ascii=False),flush=True)
    print(f'{cfg["arm"]}: {len(training)} virtual draws; {len(sampler)} used/epoch; '
          f'{len(loader)} microbatches; {math.ceil(len(sampler)/(cfg["batch_size"]*cfg["accumulate"]))} optimizer updates; '
          f'global batch {cfg["batch_size"]*cfg["accumulate"]}; ALL active backbone parameters trainable.',flush=True)
    print('Optimizer group rates:',{g.get('name','all'):g['lr'] for g in optimizer.param_groups},flush=True)
    if val_loader is None:print('No training holdout: last.ckpt ONLY; no test data used to select a best.',flush=True)
    for epoch in range(start,end):
        sampler.epoch=epoch;began=time.monotonic()
        print(f'{cfg["arm"]} epoch {epoch+1}/{cfg["epochs"]}',flush=True)
        updates,losses=train_epoch(net,loader,optimizer,cfg,device,updates)
        metrics=validate(net,val_loader,device,cfg.get('audit_per_task',0) if (epoch+1)%5==0 else 0) if val_loader is not None else None
        row=dict(epoch=epoch+1,updates=updates,lr=optimizer.param_groups[0]['lr'],losses=losses,
                 group_lrs={g.get('name','all'):g['lr'] for g in optimizer.param_groups},
                 validation=metrics,seconds=time.monotonic()-began)
        history.append(row)
        improved=metrics is not None and (best is None or metrics['macro_psnr']>best)
        if improved:best=metrics['macro_psnr']
        payload=dict(hyper_parameters=dict(model_variant=cfg['model_variant'],study_configuration=cfg),
            state_dict=net.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(device),
            completed_epochs=epoch+1,successful_updates=updates,best_score=best,history=history)
        if improved:atomic_checkpoint(directory/'best.ckpt',payload)
        atomic_checkpoint(last,payload);atomic_json(directory/'history.json',history)
        print(json.dumps(row,ensure_ascii=False),flush=True)
        if (epoch+1)%5==0:
            report=dict(epoch=epoch+1,recent5_pixel=float(np.mean([r['losses']['pixel'] for r in history[-5:]])),
                        note='Report only; no adaptive stopping/learning-rate changes')
            if metrics is not None:
                report['recent5_macro_psnr']=float(np.mean([r['validation']['macro_psnr'] for r in history[-5:]]))
                if len(history)>=10:
                    report['previous5_macro_psnr']=float(np.mean([r['validation']['macro_psnr'] for r in history[-10:-5]]))
            atomic_json(directory/f'report-{epoch+1:03d}.json',report);print('Five-epoch report:',report,flush=True)
    completed=dict(completed_epochs=end,total_epoch_horizon=cfg['epochs'],successful_updates=updates,best_score=best,
                   note='Full planned training finished' if end==cfg['epochs'] else 'Execution segment finished; not convergence; resume with SAME total horizon')
    atomic_json(directory/('training_complete.json' if end==cfg['epochs'] else 'segment_complete.json'),completed)
    print(json.dumps(completed,ensure_ascii=False),flush=True)
