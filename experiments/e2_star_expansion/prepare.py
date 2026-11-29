"""Bounded feature-only migration; no fitting or training on benchmark images."""
import json
import random
import numpy as np
import torch
from evaluate_experiment import clean_state_dict
from experiments.star_encoder_transfer.model import AdaIR as SelectedEncoder
from experiments.star_encoder_transfer.prepare import fitting_loss, probe_samples, audit
from experiments.star_encoder.prepare import paths, atomic_torch
from experiments.star_encoder_three_scale.prepare import check_prepared, accept_initialization
from experiments.star_encoder.data import dataset_args
from experiments.multiscale_tksa.data import FiveTaskDataset
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR


def build_models(cfg, device):
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Selected source weight changed')
    state = clean_state_dict(torch.load(cfg['source_checkpoint'], map_location='cpu', weights_only=False, mmap=True))
    teacher = SelectedEncoder(configuration='star_encoder_transfer_l2_joint').to(device).eval().requires_grad_(False)
    teacher.load_state_dict(state)
    student = AdaIR(configuration='e2_star_expansion_'+cfg['arm']).to(device)
    student.initialize_from_selected(state)
    for name, p in student.named_parameters():
        p.requires_grad_(cfg['arm'] == 'full' and any(name.startswith(n) for n in student.extension_prefixes))
    return teacher, student


def changed_state(student):
    return {k:v.detach().cpu().clone() for k,v in student.state_dict().items()
            if any(k.startswith(n) for n in student.extension_prefixes)}


def restore_changed(student, values):
    if set(values) != set(changed_state(student)):
        raise RuntimeError('Fitting checkpoint replacement scope changed')
    state = dict(student.state_dict()); state.update(values)
    student.load_state_dict(state)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def run(cfg, device='cuda', audit_only=False):
    root, weight, report, rolling = paths(cfg)
    if not audit_only and report.exists():
        return weight if check_prepared(cfg) else None
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    mixed = cfg['prepare_precision'] == 'bf16-mixed'
    if mixed and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unsupported')
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    teacher, student = build_models(cfg, device)
    samples = probe_samples(teacher, cfg, device)
    initial = audit(student, samples, cfg['init_tolerance'])
    print(cfg['arm']+' initial migration: '+json.dumps(initial['task_delta_psnr']), flush=True)
    if audit_only:
        return None
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root/'initial_audit.json',dict(study_fingerprint=cfg['study_fingerprint'], **initial))
    best, best_state, best_step, completed = initial, changed_state(student), 0, 0
    if cfg['arm'] == 'full':
        parameters = [p for p in student.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=cfg['prepare_lr'], weight_decay=.01)
        saved_rng = None
        if rolling.exists():
            saved = torch.load(rolling, map_location='cpu', weights_only=False)
            if saved['study_fingerprint'] != cfg['study_fingerprint']:
                raise RuntimeError('Fitting recipe changed')
            restore_changed(student,saved['changed_state']); optimizer.load_state_dict(saved['optimizer'])
            best,best_state,best_step,completed = saved['best'],saved['best_state'],saved['best_step'],saved['step']
            saved_rng = saved['rng']
        dataset = FiveTaskDataset(dataset_args(cfg,'train'))
        if saved_rng is not None:
            restore_rng(saved_rng)
        cached_epoch, keys = None, None
        student.train()
        for step in range(completed, cfg['prepare_max_steps']):
            epoch = cfg['source_epoch']+1000+step//1536
            if cached_epoch != epoch:
                dataset.sampler.set_epoch(epoch); keys = list(dataset.sampler); cached_epoch = epoch
            batch = [dataset[k] for k in keys[2*(step%1536):2*(step%1536)+2]]
            image = torch.stack([r[1] for r in batch]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = fitting_loss(teacher,student,image,'joint',mixed)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite fitting loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,float('inf'),error_if_nonfinite=True)
            optimizer.step(); completed = step+1
            if completed%cfg['prepare_check_every'] == 0 or completed == cfg['prepare_max_steps']:
                current = audit(student,samples,cfg['init_tolerance'])
                if current['worst_task_delta'] > best['worst_task_delta']:
                    best,best_state,best_step = current,changed_state(student),completed
                atomic_json(root/f'fit-{completed:04d}.json',dict(step=completed,loss=float(loss.detach()),**current))
                atomic_torch(rolling,dict(study_fingerprint=cfg['study_fingerprint'],step=completed,
                    changed_state=changed_state(student),optimizer=optimizer.state_dict(),best=best,
                    best_state=best_state,best_step=best_step,rng=rng_state()))
                print(f'E2 full fitting {completed}: '+json.dumps(current['task_delta_psnr']),flush=True)
        restore_changed(student,best_state)
    final = audit(student,samples,cfg['init_tolerance'])
    atomic_torch(weight,dict(state_dict={'net.'+k:v.detach().cpu() for k,v in student.state_dict().items()},
        preparation=dict(study_fingerprint=cfg['study_fingerprint'],completed_steps=completed,best_step=best_step)))
    atomic_json(report,dict(study_fingerprint=cfg['study_fingerprint'],passed=final['passed'],
        before_fit=initial,after_fit=final,best_additional_step=best_step,fitting_updates_executed=completed,
        targets=list(student.extension_prefixes),prepared_sha256=file_digest(weight),
        note='Selected Star E2 source; only new four full blocks fitted, teacher training features only. '
             'Baseline/DFFN require zero updates. Migration audit is NOT benchmark testing.'))
    print(cfg['arm']+(': READY' if final['passed'] else ': GATE FAILED; formal training not started'),flush=True)
    return weight if final['passed'] else None
