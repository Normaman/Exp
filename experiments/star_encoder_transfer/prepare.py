"""Matched extra-budget local/joint encoder fitting, without GT fitting targets."""
import copy
import json
from pathlib import Path
import torch
from evaluate_experiment import clean_state_dict
from experiments.soft_tksa.model import AdaIR as Source
from experiments.multiscale_tksa.data import FiveTaskDataset,TASK_IDS
from experiments.star_encoder.data import dataset_args,select_indices
from experiments.star_encoder.validation import fp32_evaluation,tensor_metrics
from experiments.star_encoder.prepare import paths,check_prepared,atomic_torch
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR


def build_models(cfg, device):
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Original source changed')
    if file_digest(cfg['warm_checkpoint']) != cfg['warm_checkpoint_sha256']:
        raise RuntimeError('Original fitting state changed')
    warm = torch.load(cfg['warm_checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    if warm['study_fingerprint'] != cfg['warm_study_fingerprint']:
        raise RuntimeError('Warm fitting recipe changed')
    state = clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True))
    teacher = Source(configuration='soft_tksa_soft').to(device).eval().requires_grad_(False)
    teacher.load_state_dict(state)
    student = AdaIR(configuration='star_encoder_transfer_'+cfg['arm']).to(device)
    student.initialize(state,warm['best_state'])
    for name,p in student.named_parameters():
        p.requires_grad_(any(name.startswith(t+'.') for t in student.targets))
    return teacher,student


def teacher_prefix(model, image):
    e1 = model.encoder_level1(model.patch_embed(image))
    return model.encoder_level2(model.down1_2(e1))


def feature_error(prediction, target, teacher_input):
    # Identical per-example normalization in all four arms prevents brighter
    # samples in a mixed batch from setting the denominator for darker ones.
    scale = (target-teacher_input).float().square().flatten(1).mean(1).detach().clamp_min(1e-6)
    error = (prediction.float()-target.float()).square().flatten(1).mean(1)
    return (error/scale).mean()


def fitting_loss(teacher, student, image, method, mixed=False):
    if method not in ('local','joint'):
        raise ValueError(method)
    references,actual,handles = {},{},[]
    for name in student.targets:
        def teacher_hook(module,args,out,name=name):
            references[name] = (args[0].detach(),out.detach())
        handles.append(teacher.get_submodule(name).register_forward_hook(teacher_hook))
        if method == 'joint':
            def student_hook(module,args,out,name=name):
                actual[name] = out
            handles.append(student.get_submodule(name).register_forward_hook(student_hook))
    try:
        with torch.no_grad(),torch.autocast(device_type=image.device.type,enabled=False):
            teacher_prefix(teacher,image.float())
        with torch.autocast(device_type=image.device.type,dtype=torch.bfloat16,enabled=mixed):
            if method == 'joint':
                student.transfer_prefix(image)
            else:
                for name,(inp,_) in references.items():
                    actual[name] = student.get_submodule(name)(inp)
            loss = torch.stack([feature_error(actual[name],target,inp)
                                for name,(inp,target) in references.items()]).mean()
        return loss
    finally:
        # The original forward tensors retain their graph for backward;
        # removing hooks prevents checkpoint recomputation changing caches.
        for handle in handles:
            handle.remove()


def probe_samples(teacher, cfg, device):
    dataset = FiveTaskDataset(dataset_args(cfg,'validation'))
    indices = select_indices(dataset,{t:cfg['prepare_per_task'] for t in TASK_IDS},'star-encoder-initialization-v1')
    samples = []
    with fp32_evaluation(teacher):
        for i in indices:
            meta,x,y = dataset[i]; x,y = x[None].to(device),y[None].to(device)
            samples.append((TASK_NAMES[int(meta[1])],str(dataset.sample_ids[i]['clean_id']),x,y,tensor_metrics(teacher(x),y)[0]))
    return samples


def audit(student, samples, tolerance):
    records = []
    with fp32_evaluation(student):
        for task,name,x,y,base in samples:
            value = tensor_metrics(student(x),y)[0]
            records.append(dict(task=task,image=name,source_psnr=base,current_psnr=value,delta=value-base))
    means = {t:sum(r['delta'] for r in records if r['task'] == t)/sum(r['task'] == t for r in records)
             for t in {r['task'] for r in records}}
    return dict(records=records,task_delta_psnr=means,worst_task_delta=min(means.values()),passed=min(means.values()) >= -tolerance)


def run(cfg, device='cuda', audit_only=False):
    if not audit_only and check_prepared(cfg):
        return paths(cfg)[1]
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; CPU preparation must be explicitly requested')
    mixed = device.type == 'cuda' and cfg['prepare_precision'] == 'bf16-mixed'
    if mixed and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 fitting unsupported')
    torch.manual_seed(cfg['seed'])
    teacher,student = build_models(cfg,device)
    samples = probe_samples(teacher,cfg,device)
    initial = audit(student,samples,cfg['init_tolerance'])
    root,weight,report,rolling = paths(cfg); root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/'warm_start_audit.json',dict(study_fingerprint=cfg['study_fingerprint'],**initial))
    print(f'{cfg["arm"]} warm-start: '+json.dumps(initial['task_delta_psnr']),flush=True)
    if audit_only:
        return None
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=cfg['prepare_lr'],weight_decay=.01)
    best,best_state,best_step = initial,copy.deepcopy(student.state_dict()),0
    completed = 0
    if rolling.exists():
        saved = torch.load(rolling,map_location=device,weights_only=False)
        if saved['study_fingerprint'] != cfg['study_fingerprint']:
            raise RuntimeError('Transfer fitting recipe changed')
        student.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer'])
        best,best_state,best_step = saved['best'],saved['best_state'],saved['best_step']
        completed = saved['step']
    dataset = FiveTaskDataset(dataset_args(cfg,'train')); cached_epoch,keys = None,None
    student.train()
    for step in range(completed,cfg['prepare_max_steps']):
        absolute_step = cfg['prepare_draw_offset']+step
        epoch = cfg['source_epoch']+1000+absolute_step//1536
        if cached_epoch != epoch:
            dataset.sampler.set_epoch(epoch); keys = list(dataset.sampler); cached_epoch = epoch
        batch = [dataset[k] for k in keys[2*(absolute_step%1536):2*(absolute_step%1536)+2]]
        image = torch.stack([r[1] for r in batch]).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = fitting_loss(teacher,student,image,cfg['fitting_method'],mixed)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite transfer fitting loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],float('inf'),error_if_nonfinite=True)
        optimizer.step(); completed = step+1
        if completed%cfg['prepare_check_every'] == 0 or completed == cfg['prepare_max_steps']:
            check = audit(student,samples,cfg['init_tolerance'])
            if check['worst_task_delta'] > best['worst_task_delta']:
                best,best_state,best_step = check,copy.deepcopy(student.state_dict()),completed
            atomic_json(root/f'fit-{completed:04d}.json',dict(step=completed,loss=float(loss.detach()),**check))
            atomic_torch(rolling,dict(study_fingerprint=cfg['study_fingerprint'],step=completed,
                state_dict=student.state_dict(),optimizer=optimizer.state_dict(),best=best,best_state=best_state,best_step=best_step))
            print(f'{cfg["arm"]} fitting {completed}: '+json.dumps(check['task_delta_psnr']),flush=True)
    student.load_state_dict(best_state)
    final = audit(student,samples,cfg['init_tolerance'])
    result = dict(study_fingerprint=cfg['study_fingerprint'],passed=final['passed'],before_fit=initial,after_fit=final,
        best_additional_step=best_step,fitting_updates_executed=completed,original_fitting_updates=cfg['prepare_draw_offset'],
        warm_best_step=cfg['warm_best_step'],fitting_method=cfg['fitting_method'],targets=list(student.targets),
        note='Fixed extra preparation budget, fresh Adam, training teacher features only; small heldout crop gate is not performance validation.')
    if final['passed']:
        atomic_torch(weight,dict(state_dict={'net.'+k:v.cpu() for k,v in student.state_dict().items()},
            preparation=dict(study_fingerprint=cfg['study_fingerprint'],completed_steps=completed,best_step=best_step)))
        result['prepared_sha256'] = file_digest(weight)
    atomic_json(report,result)
    print(f'{cfg["arm"]}: '+('READY' if final['passed'] else 'NOT READY; no formal training started'),flush=True)
    return weight if final['passed'] else None
