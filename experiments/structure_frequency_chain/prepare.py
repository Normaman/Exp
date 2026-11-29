"""Offline only: shared, bounded teacher-I/O fitting, NEVER standard test data.

Each replaced operator sees original AFEM inputs and targets. A/B/AB receive
identical fitted weights for every shared replacement. Gate ALL three arms,
not just AB. No teacher is used in formal reconstruction training.
"""
import json
import fcntl
import torch
from torch.nn import functional as F
from evaluate_experiment import clean_state_dict
from experiments.bottleneck_afem.model import AdaIR as AFEMSource
from experiments.star_encoder.prepare import atomic_torch
from experiments.star_encoder.data import select_indices
from experiments.multiscale_tksa.data import FiveTaskDataset, TASK_IDS
from experiments.star_encoder.validation import fp32_evaluation, tensor_metrics
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR, PREFIX, ARMS
from .runtime import (check_prepared, prepared_paths, preparation_fingerprint, load_payload, data_args, cpu_state)


def rank(audit):
    values = [v for arm in audit.values() for v in arm['task_delta_psnr'].values()]
    return min(values), sum(values)/len(values)


def run(cfg, device='cuda'):
    # Different requested arms share ONE preparation, including its snapshots.
    # Refuse overlapping writers instead of corrupting common initialization.
    root = prepared_paths(cfg)[0]
    root.mkdir(parents=True, exist_ok=True)
    with (root/'preparation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Shared replacement preparation is already running; no process was stopped') from error
        return _run(cfg, device)


def _run(cfg, device='cuda'):
    if check_prepared(cfg):
        return prepared_paths(cfg)[1]
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for default offline fitting')
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('AFEM source checkpoint changed')
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(2)
    state = clean_state_dict(load_payload(cfg['source_checkpoint']))
    teacher = AFEMSource(configuration='bottleneck_afem_rfem_afem').eval().requires_grad_(False).to(device)
    teacher.load_state_dict(state)
    students = {arm:AdaIR(configuration=PREFIX+arm, source_state=state).to(device).eval() for arm in ARMS}
    student = students['joint']
    for net in students.values():
        net.requires_grad_(False)
    for n,p in student.named_parameters():
        p.requires_grad_(student.is_replacement_parameter(n))
    del state
    root, _, report, rolling = prepared_paths(cfg)
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = preparation_fingerprint(cfg)
    data = FiveTaskDataset(data_args(cfg,'validation'))
    ids = select_indices(data, {t:cfg['prepare_per_task'] for t in TASK_IDS}, 'structure-frequency-init-v1')
    samples = []
    with fp32_evaluation(teacher):
        for index in ids:
            meta,x,y = data[index]
            x,y = x[None].to(device),y[None].to(device)
            samples.append((TASK_NAMES[int(meta[1])],x,y,tensor_metrics(teacher(x),y)[0]))

    def audit():
        joint_state = student.state_dict()
        for arm in ('encoder','frequency'):
            students[arm].load_joint_replacements(joint_state)
        results = {}
        for arm,net in students.items():
            rows = []
            with fp32_evaluation(net):
                for task,x,y,base in samples:
                    score = tensor_metrics(net(x),y)[0]
                    rows.append(dict(task=task,source_psnr=base,psnr=score,delta=score-base))
            delta = {TASK_NAMES[t]:sum(r['delta'] for r in rows if r['task']==TASK_NAMES[t]) /
                sum(r['task']==TASK_NAMES[t] for r in rows) for t in TASK_IDS}
            results[arm] = dict(task_delta_psnr=delta, records=rows,
                passed=min(delta.values()) >= -cfg['init_tolerance'])
        return results

    initial = audit()
    atomic_json(root/'before_fit.json',initial)
    print('Before replacement fitting: '+json.dumps({a:r['task_delta_psnr'] for a,r in initial.items()}),flush=True)
    best, best_state, completed, selected_step = initial, cpu_state(student), 0, 0
    parameters = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['prepare_lr'], weight_decay=0.)
    if rolling.exists():
        saved = load_payload(rolling)
        if saved['preparation_fingerprint'] != fingerprint:
            raise RuntimeError('Fitting resume recipe changed')
        student.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        for values in optimizer.state.values():
            for key,value in values.items():
                if isinstance(value, torch.Tensor):values[key]=value.to(device)
        completed,best,best_state = saved['step'],saved['best'],saved['best_state']
        selected_step = saved['selected_step']
    captured, contexts, handles = {}, {}, []
    for level in (2,3):
        def context_hook(module, inputs, level=level):contexts[level]=inputs[1].detach()
        handles.append(getattr(teacher,f'fre{level}').register_forward_pre_hook(context_hook))
    for path in student.replacement_paths:
        def capture(module,inputs,output,path=path):
            args = tuple(t.detach() for t in inputs)
            if path.startswith('fre'):
                args = (*args,contexts[int(path[3])])
            captured[path]=(args,output.detach())
        handles.append(teacher.get_submodule(path).register_forward_hook(capture))
    try:
        train = FiveTaskDataset(data_args(cfg,'train'))
        keys, cached_epoch = None,None
        microbatches = cfg['samples_per_epoch']//cfg['batch_size']
        end = completed if all(r['passed'] for r in best.values()) else cfg['prepare_max_steps']
        for step in range(completed,end):
            epoch = cfg['source_epoch']+1000+step//microbatches
            if epoch != cached_epoch:
                train.sampler.set_epoch(epoch)
                keys,cached_epoch = list(train.sampler),epoch
            start = cfg['batch_size']*(step%microbatches)
            x = torch.stack([train[key][1] for key in keys[start:start+cfg['batch_size']]]).to(device)
            captured.clear()
            with torch.no_grad(),torch.autocast(device_type=device.type,enabled=False):
                teacher(x.float())
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for path in student.replacement_paths:
                args,target = captured[path]
                prediction = student.get_submodule(path)(*args)
                losses.append(F.mse_loss(prediction.float(),target.float()) / target.float().square().mean().clamp_min(1e-6))
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite fitting loss; no optimizer update')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            completed=step+1
            if completed%cfg['prepare_check_every']==0 or completed==end:
                result=audit()
                if rank(result)>rank(best):best,best_state,selected_step=result,cpu_state(student),completed
                atomic_json(root/f'fit-{completed:04d}.json',dict(step=completed,loss=float(loss.detach()),arms=result))
                atomic_torch(rolling,dict(preparation_fingerprint=fingerprint,step=completed,
                    state_dict=cpu_state(student),optimizer=optimizer.state_dict(),best=best,best_state=best_state,
                    selected_step=selected_step))
                print(f'Shared fitting {completed}: '+json.dumps({a:r['task_delta_psnr'] for a,r in result.items()}),flush=True)
                if all(r['passed'] for r in best.values()):break
    finally:
        for handle in handles:handle.remove()
    student.load_state_dict(best_state)
    after=audit()
    result=dict(preparation_fingerprint=fingerprint,passed=all(r['passed'] for r in after.values()),
        before_fit=initial,after_fit=after,updates_executed=completed,selected_step=selected_step,
        note='Common frozen-AFEM TRAIN-input operator fitting; small fixed holdout gate, NOT evidence of gain. '
             'No original continuation, no test images, no GT fitting loss; old replaced operators absent.')
    if not result['passed']:
        atomic_json(report,result)
        raise RuntimeError(f'Bounded fitting did not pass ALL A/B/AB initialization gates; formal training NOT started. Inspect {report}')
    hashes={}
    for arm,net in students.items():
        weights=root/(arm+'.ckpt')
        atomic_torch(weights,dict(state_dict={'net.'+k:v for k,v in cpu_state(net).items()},
            preparation=dict(fingerprint=fingerprint,arm=arm)))
        hashes[arm]=file_digest(weights)
    result['prepared_sha256']=hashes
    atomic_json(report,result)
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('AFEM source changed during preparation')
    return prepared_paths(cfg)[1]
