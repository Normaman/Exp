"""Bounded common FUNCTION migration, run offline only when user launches it.

Teacher outputs/features are targets; clean images are used ONLY for held-out
approval metrics. It is not restoration training or a source of innovation.
"""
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
from .model import AdaIR,PREFIX,STAGES
from .runtime import prepared_paths,check_prepared,cpu_state,data_args,load_payload,migration_fingerprint


def run(cfg,device='cuda'):
    if check_prepared(cfg):return prepared_paths(cfg)[1]
    device=torch.device(device);torch.manual_seed(cfg['seed']);torch.set_num_threads(2)
    state=clean_state_dict(load_payload(cfg['source_checkpoint']))
    teacher=Source(configuration='star_encoder_transfer_l2_joint').eval().requires_grad_(False).to(device)
    teacher.load_state_dict(state)
    student=AdaIR(configuration=PREFIX+'dynamic',source_state=state).eval().to(device)
    del state
    student.set_neutral_gains(True)
    for name,p in student.named_parameters():
        p.requires_grad_(student.is_replacement_parameter(name) and '.gain_generator.' not in name)
    parameters=[p for p in student.parameters() if p.requires_grad]
    root,weights,report,rolling=prepared_paths(cfg);root.mkdir(parents=True,exist_ok=True)
    fingerprint=migration_fingerprint(cfg)
    data=FiveTaskDataset(data_args(cfg,'validation'))
    indices=select_indices(data,{t:cfg['prepare_per_task'] for t in TASK_IDS},'stage-adaptir-migration-v1')
    samples=[]
    with fp32_evaluation(teacher):
        for index in indices:
            meta,x,y=data[index];x,y=x[None].to(device),y[None].to(device)
            samples.append((TASK_NAMES[int(meta[1])],x,y,tensor_metrics(teacher(x),y)[0]))

    def audit():
        rows=[]
        with fp32_evaluation(student):
            for task,x,y,base in samples:
                score=tensor_metrics(student(x),y)[0]
                rows.append(dict(task=task,source_psnr=base,current_psnr=score,delta=score-base))
        deltas={TASK_NAMES[t]:sum(r['delta'] for r in rows if r['task']==TASK_NAMES[t])/
                sum(r['task']==TASK_NAMES[t] for r in rows) for t in TASK_IDS}
        worst=min(deltas.values())
        return dict(records=rows,task_delta_psnr=deltas,worst_task_delta=worst,passed=worst>=-cfg['init_tolerance'])

    before=audit();atomic_json(root/'before_fit.json',before)
    print('Stage reconstruction BEFORE migration: '+json.dumps(before['task_delta_psnr']),flush=True)
    best,best_state,completed=before,cpu_state(student),0
    optimizer=torch.optim.AdamW(parameters,lr=cfg['prepare_lr'],weight_decay=.01)
    if rolling.exists():
        saved=load_payload(rolling)
        if saved['migration_fingerprint']!=fingerprint:raise RuntimeError('Fitting resume recipe changed')
        student.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
        completed,best,best_state=saved['step'],saved['best'],saved['best_state']
    captured={};handles=[]
    def capture(name):
        def hook(module,inputs,output):captured[name]=output.detach()
        return hook
    for name in ('fre1','fre2','fre3',*STAGES):
        module=teacher.get_submodule(name) if name.startswith('fre') else teacher.get_submodule(name)[-1]
        handles.append(module.register_forward_hook(capture(name)))
    train=FiveTaskDataset(data_args(cfg,'train'));keys,cached_epoch=None,None
    micro=cfg['samples_per_epoch']//cfg['batch_size']
    try:
        for step in range(completed,completed if best['passed'] else cfg['prepare_max_steps']):
            epoch=cfg['source_epoch']+1000+step//micro
            if epoch!=cached_epoch:train.sampler.set_epoch(epoch);keys=list(train.sampler);cached_epoch=epoch
            start=cfg['batch_size']*(step%micro)
            batch=[train[key] for key in keys[start:start+cfg['batch_size']]]
            x=torch.stack([row[1] for row in batch]).to(device)
            captured.clear()
            with torch.no_grad(),torch.autocast(device_type=device.type,enabled=False):target=teacher(x.float())
            optimizer.zero_grad(set_to_none=True)
            prediction,stages=student(x.float(),return_stages=True)
            image_loss=F.l1_loss(prediction.float(),target.float())
            feature_loss=torch.stack([F.mse_loss(stages[name].float(),value.float())/
                value.float().square().mean().clamp_min(1e-6) for name,value in captured.items()]).mean()
            loss=image_loss+cfg['prepare_feature_weight']*feature_loss
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite common fitting loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step();completed=step+1
            if completed%cfg['prepare_check_every']==0 or completed==cfg['prepare_max_steps']:
                check=audit()
                if check['worst_task_delta']>best['worst_task_delta']:best,best_state=check,cpu_state(student)
                atomic_json(root/f'fit-{completed:04d}.json',dict(step=completed,loss=float(loss.detach()),**check))
                atomic_torch(rolling,dict(migration_fingerprint=fingerprint,step=completed,state_dict=cpu_state(student),
                    optimizer=optimizer.state_dict(),best=best,best_state=best_state))
                print(f'Common stage migration {completed}: '+json.dumps(check['task_delta_psnr']),flush=True)
                if best['passed']:break
    finally:
        for handle in handles:handle.remove()
    student.load_state_dict(best_state);after=audit()
    spectral=AdaIR(configuration=PREFIX+'spectral').to(device).eval();spectral.load_migration(best_state)
    difference=0.
    with fp32_evaluation(student,spectral):
        for _,x,_,_ in samples:difference=max(difference,float((student(x)-spectral(x)).abs().max()))
    outcome=dict(migration_fingerprint=fingerprint,passed=after['passed'] and difference<1e-4,
        before_fit=before,after_fit=after,fitting_updates_executed=completed,
        common_initial_output_max_difference=difference,parameters=student.parameter_summary(),
        note='Shared training-input teacher RGB+stage feature fitting, not GT fitting. '
             'All gains neutral, original encoder/latent/GDFN/guide weights fixed. '
             'Small fixed holdout approval is NOT test effectiveness or universal no-regression assurance.')
    if not outcome['passed']:
        atomic_json(report,outcome)
        raise RuntimeError(f'Bounded stage migration failed; formal training NOT started. Inspect {report}')
    atomic_torch(weights,dict(state_dict={'net.'+k:v for k,v in best_state.items()},
        preparation=dict(migration_fingerprint=fingerprint,version=1)))
    outcome['prepared_sha256']=file_digest(weights);atomic_json(report,outcome)
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Source changed')
    print('Common stage migration approved: '+str(weights),flush=True)
    return weights
