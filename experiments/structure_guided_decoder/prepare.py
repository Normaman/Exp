"""Bounded TRAIN-input-only teacher I/O fitting; never train the source model."""
import json
import torch
import torch.nn.functional as F
from evaluate_experiment import clean_state_dict
from experiments.star_encoder_transfer.model import AdaIR as Source
from experiments.star_encoder.prepare import atomic_torch
from experiments.star_encoder.data import select_indices
from experiments.multiscale_tksa.data import FiveTaskDataset,TASK_IDS
from experiments.star_encoder.validation import fp32_evaluation,tensor_metrics
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR,PREFIX
from .runtime import prepared_paths,check_prepared,cpu_state,data_args,load_payload


def run(cfg,device='cuda'):
    if check_prepared(cfg):return prepared_paths(cfg)[1]
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:raise RuntimeError('Source changed')
    device = torch.device(device); torch.manual_seed(cfg['seed']); torch.set_num_threads(2)
    state = clean_state_dict(load_payload(cfg['source_checkpoint']))
    teacher = Source(configuration='star_encoder_transfer_l2_joint').eval().requires_grad_(False).to(device)
    teacher.load_state_dict(state)
    student = AdaIR(configuration=PREFIX+cfg['arm'],source_state=state).to(device).eval()
    del state
    root,weight,report,rolling = prepared_paths(cfg);root.mkdir(parents=True,exist_ok=True)
    validation = FiveTaskDataset(data_args(cfg,'validation'))
    indices = select_indices(validation,{t:cfg['prepare_per_task'] for t in TASK_IDS},'structure-decoder-migration-v1')
    samples = []
    with fp32_evaluation(teacher):
        for index in indices:
            meta,x,y = validation[index];x,y=x[None].to(device),y[None].to(device)
            samples.append((TASK_NAMES[int(meta[1])],x,y,tensor_metrics(teacher(x),y)[0]))

    def audit():
        rows = []
        with fp32_evaluation(student):
            for task,x,y,base in samples:
                current = tensor_metrics(student(x),y)[0]
                rows.append(dict(task=task,source_psnr=base,current_psnr=current,delta=current-base))
        delta = {TASK_NAMES[t]:sum(r['delta'] for r in rows if r['task']==TASK_NAMES[t])/
                 sum(r['task']==TASK_NAMES[t] for r in rows) for t in TASK_IDS}
        worst = min(delta.values())
        return dict(records=rows,task_delta_psnr=delta,worst_task_delta=worst,passed=worst>=-cfg['init_tolerance'])

    initial = audit();atomic_json(root/'before_fit.json',initial)
    print('Migration BEFORE fitting: '+json.dumps(initial['task_delta_psnr']),flush=True)
    best,best_state,completed = initial,cpu_state(student),0
    # Decoder changes are function-preserving at zero innovation. Fre changes
    # are real replacements, so only their new aggregation is locally fitted.
    for name,p in student.named_parameters():p.requires_grad_('.aggregation.' in name)
    parameters = [p for p in student.parameters() if p.requires_grad]
    if not initial['passed'] and (not parameters or cfg['prepare_max_steps']==0):
        atomic_json(report,dict(study_fingerprint=cfg['study_fingerprint'],passed=False,before_fit=initial))
        raise RuntimeError('Initialization damaged; fitting disabled/unavailable, formal training was not started')
    if not initial['passed']:
        optimizer = torch.optim.AdamW(parameters,lr=cfg['prepare_lr'],weight_decay=.01)
        if rolling.exists():
            saved = load_payload(rolling)
            if saved['study_fingerprint'] != cfg['study_fingerprint']:raise RuntimeError('Migration recipe changed')
            student.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
            # torch.load map_location=cpu must be followed by optimizer-state
            # device transfer because this migration optimizer is not Lightning.
            for state in optimizer.state.values():
                for key,value in state.items():
                    if isinstance(value,torch.Tensor):state[key]=value.to(device)
            completed,best,best_state = saved['step'],saved['best'],saved['best_state']
        captured = {};handles = []
        for name in ('fre1','fre2','fre3'):
            def capture(module,inputs,output,name=name):
                captured[name]=(inputs[1].detach(),output.detach())
            handles.append(getattr(teacher,name).register_forward_hook(capture))
        dataset = FiveTaskDataset(data_args(cfg,'train'))
        keys,cached_epoch = None,None
        try:
            for step in range(completed,completed if best['passed'] else cfg['prepare_max_steps']):
                epoch = cfg['source_epoch']+1000+step//1536
                if epoch != cached_epoch:
                    dataset.sampler.set_epoch(epoch);keys=list(dataset.sampler);cached_epoch=epoch
                batch = [dataset[key] for key in keys[2*(step%1536):2*(step%1536)+2]]
                x = torch.stack([item[1] for item in batch]).to(device)
                with torch.no_grad(),torch.autocast(device_type=device.type,enabled=False):teacher(x.float())
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for name,(feature,target) in captured.items():
                    prediction,_ = getattr(student,name)(x,feature)
                    losses.append(F.mse_loss(prediction.float(),target.float())/
                                  target.float().square().mean().detach().clamp_min(1e-6))
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite functional migration loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
                optimizer.step();completed=step+1
                if completed%cfg['prepare_check_every']==0 or completed==cfg['prepare_max_steps']:
                    check = audit()
                    if check['worst_task_delta']>best['worst_task_delta']:best,best_state=check,cpu_state(student)
                    atomic_json(root/f'fit-{completed:04d}.json',dict(step=completed,loss=float(loss.detach()),**check))
                    atomic_torch(rolling,dict(study_fingerprint=cfg['study_fingerprint'],step=completed,
                        state_dict=cpu_state(student),optimizer=optimizer.state_dict(),best=best,best_state=best_state))
                    print(f'Migration {completed}/{cfg["prepare_max_steps"]}: '+json.dumps(check['task_delta_psnr']),flush=True)
                    if best['passed']:break
        finally:
            for handle in handles:handle.remove()
    student.load_state_dict(best_state);after=audit()
    for name,p in student.named_parameters():p.requires_grad_(not student.is_permanently_frozen_parameter(name))
    outcome = dict(study_fingerprint=cfg['study_fingerprint'],passed=after['passed'],before_fit=initial,
        after_fit=after,fitting_updates_executed=completed,parameters=student.parameter_summary(),
        note='Only new Fre aggregation fitted to frozen teacher I/O on TRAIN images. '
             'Small training-side validation checks migration, not final method effectiveness. '
             'No source continuation, no test-image fitting, no permanent teacher/legacy branch.')
    if not after['passed']:
        atomic_json(report,outcome)
        raise RuntimeError(f'Bounded migration failed the {cfg["init_tolerance"]} dB per-task gate; '
                           f'formal training NOT started. Inspect {report}')
    atomic_torch(weight,dict(state_dict={'net.'+k:v for k,v in best_state.items()},
        preparation=dict(study_fingerprint=cfg['study_fingerprint'],version=1)))
    outcome['prepared_sha256']=file_digest(weight);atomic_json(report,outcome)
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:raise RuntimeError('Source unexpectedly changed')
    print('Migration approved; prepared weights: '+str(weight),flush=True)
    return weight
