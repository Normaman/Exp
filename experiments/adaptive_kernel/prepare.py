"""Bounded common teacher-I/O migration, executed OFFLINE by the user only."""
import json
import torch
from torch.nn import functional as F
from evaluate_experiment import clean_state_dict
from experiments.star_encoder_transfer.model import AdaIR as Source
from experiments.star_encoder.prepare import atomic_torch
from experiments.star_encoder.data import select_indices
from experiments.multiscale_tksa.data import FiveTaskDataset,TASK_IDS
from experiments.star_encoder.validation import fp32_evaluation,tensor_metrics
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR,PREFIX
from .runtime import (prepared_paths,check_prepared,cpu_state,data_args,load_payload,migration_fingerprint)


def run(cfg,device='cuda'):
    if check_prepared(cfg):return prepared_paths(cfg)[1]
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Source changed')
    device=torch.device(device);torch.manual_seed(cfg['seed']);torch.set_num_threads(2)
    state=clean_state_dict(load_payload(cfg['source_checkpoint']))
    teacher=Source(configuration='star_encoder_transfer_l2_joint').eval().requires_grad_(False).to(device)
    teacher.load_state_dict(state)
    student=AdaIR(configuration=PREFIX+'dynamic',source_state=state).to(device).eval()
    del state
    root,weights,report,rolling=prepared_paths(cfg);root.mkdir(parents=True,exist_ok=True)
    fingerprint=migration_fingerprint(cfg)
    dataset=FiveTaskDataset(data_args(cfg,'validation'))
    indices=select_indices(dataset,{t:cfg['prepare_per_task'] for t in TASK_IDS},'adaptive-kernel-migration-v1')
    samples=[]
    with fp32_evaluation(teacher):
        for index in indices:
            meta,x,y=dataset[index];x,y=x[None].to(device),y[None].to(device)
            samples.append((TASK_NAMES[int(meta[1])],x,y,tensor_metrics(teacher(x),y)[0]))

    def audit():
        rows=[]
        with fp32_evaluation(student):
            for task,x,y,base in samples:
                current=tensor_metrics(student(x),y)[0]
                rows.append(dict(task=task,source_psnr=base,current_psnr=current,delta=current-base))
        deltas={TASK_NAMES[t]:sum(r['delta'] for r in rows if r['task']==TASK_NAMES[t])/
                sum(r['task']==TASK_NAMES[t] for r in rows) for t in TASK_IDS}
        worst=min(deltas.values())
        return dict(records=rows,task_delta_psnr=deltas,worst_task_delta=worst,passed=worst>=-cfg['init_tolerance'])

    initial=audit();atomic_json(root/'before_fit.json',initial)
    print('Common dynamic-kernel migration BEFORE: '+json.dumps(initial['task_delta_psnr']),flush=True)
    best,best_state,completed=initial,cpu_state(student),0
    # Only the NEW operator is fitted, with neutral frequency/spatial gains.
    # Outer CA/scales and all teacher/backbone weights stay unchanged.
    for name,p in student.named_parameters():
        p.requires_grad_(name.startswith('fre3.operator.') and '.gain_generator.' not in name)
    parameters=[p for p in student.parameters() if p.requires_grad]
    if not initial['passed'] and cfg['prepare_max_steps']==0:
        atomic_json(report,dict(migration_fingerprint=fingerprint,passed=False,before_fit=initial))
        raise RuntimeError('Initialization gate failed and migration is disabled; formal training NOT started')
    if not initial['passed']:
        optimizer=torch.optim.AdamW(parameters,lr=cfg['prepare_lr'],weight_decay=.01)
        if rolling.exists():
            saved=load_payload(rolling)
            if saved['migration_fingerprint']!=fingerprint:raise RuntimeError('Fitting resume recipe changed')
            student.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
            for values in optimizer.state.values():
                for key,value in values.items():
                    if isinstance(value,torch.Tensor):values[key]=value.to(device)
            completed,best,best_state=saved['step'],saved['best'],saved['best_state']
        captured={}
        def capture(module,inputs,output):captured.update(feature=inputs[1].detach(),target=output.detach())
        handle=teacher.fre3.register_forward_hook(capture)
        data=FiveTaskDataset(data_args(cfg,'train'));keys,cached_epoch=None,None
        microbatches=cfg['samples_per_epoch']//cfg['batch_size']
        try:
            for step in range(completed,completed if best['passed'] else cfg['prepare_max_steps']):
                epoch=cfg['source_epoch']+1000+step//microbatches
                if epoch!=cached_epoch:data.sampler.set_epoch(epoch);keys=list(data.sampler);cached_epoch=epoch
                start=cfg['batch_size']*(step%microbatches)
                batch=[data[key] for key in keys[start:start+cfg['batch_size']]]
                x=torch.stack([item[1] for item in batch]).to(device)
                with torch.no_grad(),torch.autocast(device_type=device.type,enabled=False):teacher(x.float())
                optimizer.zero_grad(set_to_none=True)
                target=captured['target'];prediction=student.fre3(x,captured['feature'])
                loss=F.mse_loss(prediction.float(),target.float())/target.float().square().mean().clamp_min(1e-6)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite common migration loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
                optimizer.step();completed=step+1
                if completed%cfg['prepare_check_every']==0 or completed==cfg['prepare_max_steps']:
                    check=audit()
                    if check['worst_task_delta']>best['worst_task_delta']:best,best_state=check,cpu_state(student)
                    atomic_json(root/f'fit-{completed:04d}.json',dict(step=completed,loss=float(loss.detach()),**check))
                    atomic_torch(rolling,dict(migration_fingerprint=fingerprint,step=completed,state_dict=cpu_state(student),
                        optimizer=optimizer.state_dict(),best=best,best_state=best_state))
                    print(f'Common migration {completed}: '+json.dumps(check['task_delta_psnr']),flush=True)
                    if best['passed']:break
        finally:handle.remove()
    student.load_state_dict(best_state);after=audit()
    # Check the ACTUAL two initial models on the same holdout. This is not
    # ground-truth fitting, and never uses the standard test images.
    spectral=AdaIR(configuration=PREFIX+'spectral').to(device).eval()
    spectral.load_migration(best_state)
    max_difference=0.
    with fp32_evaluation(student,spectral):
        for _,x,_,_ in samples:
            max_difference=max(max_difference,float((student(x)-spectral(x)).abs().max()))
    for name,p in student.named_parameters():p.requires_grad_(not student.is_permanently_frozen_parameter(name))
    outcome=dict(migration_fingerprint=fingerprint,passed=after['passed'] and max_difference<1e-4,
        before_fit=initial,after_fit=after,common_initial_output_max_difference=max_difference,
        fitting_updates_executed=completed,parameters=student.parameter_summary(),
        note='Shared TRAIN-input-only Fre3 teacher-I/O fitting; gains frozen at1. '
             'No teacher/test/GT targets in fitting loss. Small holdout gate is not evidence of effectiveness. '
             'Same prepared weights and neutral gains for both arms; no original continuation training.')
    if not outcome['passed']:
        atomic_json(report,outcome)
        raise RuntimeError(f'Bounded common migration failed; formal training NOT started. Inspect {report}')
    atomic_torch(weights,dict(state_dict={'net.'+k:v for k,v in best_state.items()},
        preparation=dict(migration_fingerprint=fingerprint,version=1)))
    outcome['prepared_sha256']=file_digest(weights);atomic_json(report,outcome)
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Source changed')
    print('Common migration approved: '+str(weights),flush=True)
    return weights
