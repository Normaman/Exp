"""Bounded, training-input-only functional initialization; offline user invocation."""
import copy
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from evaluate_experiment import clean_state_dict
from experiments.soft_tksa.model import AdaIR as Source
from experiments.multiscale_tksa.data import FiveTaskDataset, TASK_IDS
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR
from .data import dataset_args, select_indices
from .validation import fp32_evaluation, tensor_metrics


def atomic_torch(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(payload, temporary); temporary.replace(path)


def paths(cfg):
    root = Path(cfg['report_directory'])/'preparation'
    return root, root/'prepared.ckpt', root/'report.json', root/'fit-last.pt'


def check_prepared(cfg):
    root, weight, report, _ = paths(cfg)
    if not weight.exists() or not report.exists():
        return False
    data = json.loads(report.read_text())
    if data.get('study_fingerprint') != cfg['study_fingerprint']:
        raise RuntimeError('Prepared initialization/provenance changed; use a new tag or restore its files')
    if not data.get('passed'):
        return False
    if data.get('prepared_sha256') != file_digest(weight):
        raise RuntimeError('Prepared initialization checksum changed')
    return True


def run(cfg, device='cuda'):
    if check_prepared(cfg):
        return paths(cfg)[1]
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Source weight changed')
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU preparation can be explicitly requested')
    torch.manual_seed(cfg['seed'])
    teacher = Source(configuration='soft_tksa_soft').eval().requires_grad_(False).to(device)
    state = clean_state_dict(torch.load(cfg['source_checkpoint'], map_location='cpu', weights_only=False, mmap=True))
    teacher.load_state_dict(state)
    student = AdaIR(configuration='star_encoder_'+cfg['arm']).to(device)
    student.load_state_dict(state, strict=False)
    del state
    validation = FiveTaskDataset(dataset_args(cfg, 'validation'))
    indices = select_indices(validation, {t:cfg['prepare_per_task'] for t in TASK_IDS}, 'star-encoder-initialization-v1')
    samples = []
    with fp32_evaluation(teacher):
        for i in indices:
            meta, x, y = validation[i]; x, y = x[None].to(device), y[None].to(device)
            samples.append((TASK_NAMES[int(meta[1])], x, y, tensor_metrics(teacher(x), y)[0]))

    def audit():
        results = []
        with fp32_evaluation(student):
            for task, x, y, base in samples:
                value = tensor_metrics(student(x), y)[0]
                results.append(dict(task=task, source_psnr=base, current_psnr=value, delta=value-base))
        means = {t:sum(r['delta'] for r in results if r['task'] == t)/sum(r['task'] == t for r in results)
                 for t in {r['task'] for r in results}}
        return dict(records=results, task_delta_psnr=means, worst_task_delta=min(means.values()),
                    passed=min(means.values()) >= -cfg['init_tolerance'])

    root, weight, report, rolling = paths(cfg)
    root.mkdir(parents=True, exist_ok=True)
    initial = audit(); atomic_json(root/'before_fit.json', initial)
    print('Pure replacement, before fitting:', json.dumps(initial['task_delta_psnr']), flush=True)
    if cfg['arm'] == 'control' or initial['passed']:
        best, best_state, completed = initial, copy.deepcopy(student.state_dict()), 0
    else:
        # Only the four replacement blocks are optimized. The teacher and all
        # untouched student weights remain frozen; GT is never the fitting target.
        for name, parameter in student.named_parameters():
            parameter.requires_grad_(any(name.startswith(t+'.') for t in student.targets))
        optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=cfg['prepare_lr'], weight_decay=.01)
        dataset = FiveTaskDataset(dataset_args(cfg, 'train'))
        captured = {}
        handles = []
        for name in student.targets:
            def capture(module, args, out, name=name):
                captured[name] = (args[0].detach(), out.detach())
            handles.append(teacher.get_submodule(name).register_forward_hook(capture))
        best, best_state, completed, stale = initial, copy.deepcopy(student.state_dict()), 0, 0
        if rolling.exists():
            resume = torch.load(rolling, map_location=device, weights_only=False)
            if resume['study_fingerprint'] != cfg['study_fingerprint']:
                raise RuntimeError('Fitting recipe changed')
            student.load_state_dict(resume['state_dict']); optimizer.load_state_dict(resume['optimizer'])
            best, best_state, completed, stale = resume['best'], resume['best_state'], resume['step'], resume['stale']
        cached_epoch, keys = None, None
        try:
            already_finished = completed >= cfg['prepare_min_steps'] and (best['passed'] or stale >= cfg['prepare_patience'])
            for step in range(completed, completed if already_finished else cfg['prepare_max_steps']):
                epoch = cfg['source_epoch']+1000+step//1536
                if epoch != cached_epoch:
                    dataset.sampler.set_epoch(epoch); keys = list(dataset.sampler); cached_epoch = epoch
                batch = [dataset[k] for k in keys[2*(step%1536):2*(step%1536)+2]]
                x = torch.stack([r[1] for r in batch]).to(device)
                with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                    teacher(x)
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for name, (feature, target) in captured.items():
                    # Relative error is normalized by the teacher's residual,
                    # so copying its large identity skip cannot hide a poor fit.
                    prediction = student.get_submodule(name)(feature)
                    scale = (target-feature).square().mean().detach().clamp_min(1e-6)
                    losses.append(F.mse_loss(prediction, target)/scale)
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite functional fitting loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], float('inf'), error_if_nonfinite=True)
                optimizer.step(); completed = step+1
                if completed % cfg['prepare_check_every'] == 0 or completed == cfg['prepare_max_steps']:
                    check = audit()
                    if check['worst_task_delta'] > best['worst_task_delta']:
                        best, best_state, stale = check, copy.deepcopy(student.state_dict()), 0
                    else:
                        stale += 1
                    atomic_json(root/f'fit-{completed:04d}.json', dict(step=completed, loss=float(loss.detach()), **check))
                    atomic_torch(rolling, dict(study_fingerprint=cfg['study_fingerprint'], step=completed,
                        state_dict=student.state_dict(), optimizer=optimizer.state_dict(), best=best,
                        best_state=best_state, stale=stale))
                    print(f'Functional fitting {completed}: '+json.dumps(check['task_delta_psnr']), flush=True)
                    if completed >= cfg['prepare_min_steps'] and (best['passed'] or stale >= cfg['prepare_patience']):
                        break
        finally:
            for handle in handles:
                handle.remove()
    student.load_state_dict(best_state)
    best = audit()
    outcome = dict(study_fingerprint=cfg['study_fingerprint'], passed=best['passed'], before_fit=initial,
                   after_fit=best, fitting_updates_executed=completed, model_parameter_count=sum(p.numel() for p in student.parameters()),
                   note='Small fixed training-side holdout pilot, not a guarantee of generalization; fitting uses training teacher I/O, no GT target.')
    if not best['passed']:
        atomic_json(report, outcome)
        raise RuntimeError(f'Pure replacement still damages a validation task by more than {cfg["init_tolerance"]} dB; '
                           f'formal training was not started. Inspect {report}. Fitting was bounded, not run indefinitely.')
    atomic_torch(weight, dict(state_dict={'net.'+k:v.cpu() for k,v in student.state_dict().items()},
                             preparation=dict(study_fingerprint=cfg['study_fingerprint'], completed_steps=completed)))
    outcome['prepared_sha256'] = file_digest(weight)
    atomic_json(report, outcome)
    return weight
