"""Fixed-budget joint feature fitting through all three encoder scales."""
import copy
import json
import torch
from evaluate_experiment import clean_state_dict
from experiments.soft_tksa.model import AdaIR as Source
from experiments.multiscale_tksa.data import FiveTaskDataset
from experiments.star_encoder.data import dataset_args
from experiments.star_encoder.prepare import paths, atomic_torch
from experiments.star_encoder_transfer.prepare import feature_error, probe_samples, audit
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR


def check_prepared(cfg):
    root,weight,report,_ = paths(cfg)
    if not weight.exists() or not report.exists():
        return False
    data = json.loads(report.read_text())
    if (data.get('study_fingerprint') != cfg['study_fingerprint']
            or data.get('prepared_sha256') != file_digest(weight)):
        raise RuntimeError('Three-scale prepared evidence changed')
    if data['passed']:
        return True
    accepted = root/'acceptance.json'
    if not accepted.exists():
        return False
    decision = json.loads(accepted.read_text())
    if (decision != dict(study_fingerprint=cfg['study_fingerprint'],accepted_for_training=True,
                         report_sha256=file_digest(report),prepared_sha256=file_digest(weight),
                         mode='explicit_accept_initialization_flag')):
        raise RuntimeError('Initialization acceptance differs from the audited weights')
    return True


def accept_initialization(cfg):
    root,weight,report,_ = paths(cfg)
    data = json.loads(report.read_text())
    if (data.get('study_fingerprint') != cfg['study_fingerprint']
            or data.get('prepared_sha256') != file_digest(weight)):
        raise RuntimeError('Cannot accept changed or incomplete preparation')
    if not data['passed']:
        atomic_json(root/'acceptance.json',dict(study_fingerprint=cfg['study_fingerprint'],accepted_for_training=True,
            report_sha256=file_digest(report),prepared_sha256=file_digest(weight),mode='explicit_accept_initialization_flag'))
    return check_prepared(cfg)


def build_models(cfg, device):
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Soft-TKSA source changed')
    state = clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True))
    teacher = Source(configuration='soft_tksa_soft').to(device).eval().requires_grad_(False)
    teacher.load_state_dict(state)
    student = AdaIR().to(device)
    student.load_state_dict(state,strict=False)
    for name,p in student.named_parameters():
        p.requires_grad_(any(name.startswith(t+'.') for t in student.targets))
    return teacher,student


def fitting_loss(teacher, student, image, mixed=False):
    reference,actual,handles = {},{},[]
    for name in student.targets:
        def th(module,args,out,name=name):
            reference[name] = (args[0].detach(),out.detach())
        def sh(module,args,out,name=name):
            actual[name] = out
        handles.append(teacher.get_submodule(name).register_forward_hook(th))
        handles.append(student.get_submodule(name).register_forward_hook(sh))
    try:
        with torch.no_grad(),torch.autocast(device_type=image.device.type,enabled=False):
            e1 = teacher.encoder_level1(teacher.patch_embed(image.float()))
            e2 = teacher.encoder_level2(teacher.down1_2(e1))
            teacher.encoder_level3(teacher.down2_3(e2))
        with torch.autocast(device_type=image.device.type,dtype=torch.bfloat16,enabled=mixed):
            student.preparation_prefix(image)
            return torch.stack([feature_error(actual[n],out,inp) for n,(inp,out) in reference.items()]).mean()
    finally:
        for handle in handles:
            handle.remove()


def run(cfg, device='cuda', audit_only=False):
    root,weight,report,rolling = paths(cfg)
    if not audit_only and report.exists() and weight.exists():
        # Completed bounded preparation is not repeated after a failed gate.
        return weight if check_prepared(cfg) else None
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    mixed = cfg['prepare_precision'] == 'bf16-mixed'
    if mixed and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unsupported')
    torch.manual_seed(cfg['seed'])
    teacher,student = build_models(cfg,device)
    samples = probe_samples(teacher,cfg,device)
    initial = audit(student,samples,cfg['init_tolerance'])
    if audit_only:
        print(json.dumps(initial,indent=2),flush=True)
        return None
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/'initial_audit.json',dict(study_fingerprint=cfg['study_fingerprint'],**initial))
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=cfg['prepare_lr'],weight_decay=.01)
    best,best_state,best_step,completed = initial,copy.deepcopy(student.state_dict()),0,0
    if rolling.exists():
        saved = torch.load(rolling,map_location=device,weights_only=False)
        if saved['study_fingerprint'] != cfg['study_fingerprint']:
            raise RuntimeError('Three-scale fitting recipe changed')
        student.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer'])
        best,best_state,best_step,completed = saved['best'],saved['best_state'],saved['best_step'],saved['step']
    dataset = FiveTaskDataset(dataset_args(cfg,'train'))
    cached_epoch,keys = None,None
    student.train()
    for step in range(completed,cfg['prepare_max_steps']):
        epoch = cfg['source_epoch']+1000+step//1536
        if epoch != cached_epoch:
            dataset.sampler.set_epoch(epoch); keys = list(dataset.sampler); cached_epoch = epoch
        batch = [dataset[k] for k in keys[2*(step%1536):2*(step%1536)+2]]
        image = torch.stack([r[1] for r in batch]).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = fitting_loss(teacher,student,image,mixed)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite three-scale fitting loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],float('inf'),error_if_nonfinite=True)
        optimizer.step(); completed = step+1
        if completed%cfg['prepare_check_every'] == 0 or completed == cfg['prepare_max_steps']:
            current = audit(student,samples,cfg['init_tolerance'])
            if current['worst_task_delta'] > best['worst_task_delta']:
                best,best_state,best_step = current,copy.deepcopy(student.state_dict()),completed
            atomic_json(root/f'fit-{completed:04d}.json',dict(step=completed,loss=float(loss.detach()),**current))
            atomic_torch(rolling,dict(study_fingerprint=cfg['study_fingerprint'],step=completed,
                state_dict=student.state_dict(),optimizer=optimizer.state_dict(),best=best,best_state=best_state,best_step=best_step))
            print(f'Three-scale joint fitting {completed}: '+json.dumps(current['task_delta_psnr']),flush=True)
    student.load_state_dict(best_state)
    final = audit(student,samples,cfg['init_tolerance'])
    atomic_torch(weight,dict(state_dict={'net.'+k:v.cpu() for k,v in student.state_dict().items()},
        preparation=dict(study_fingerprint=cfg['study_fingerprint'],completed_steps=completed,best_step=best_step)))
    atomic_json(report,dict(study_fingerprint=cfg['study_fingerprint'],passed=final['passed'],
        before_fit=initial,after_fit=final,best_additional_step=best_step,fitting_updates_executed=completed,
        targets=list(student.targets),prepared_sha256=file_digest(weight),
        note='Six main encoder replacements, fresh soft-TKSA source, joint feature fitting only. Small crop audit is not a test result.'))
    print('Three-scale preparation finished: '+('READY' if final['passed'] else 'GATE FAILED; see report, no formal training started.'),flush=True)
    return weight if final['passed'] else None
