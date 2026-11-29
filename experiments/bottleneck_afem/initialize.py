"""Initialization AUDIT ONLY: no fitting, backward, optimizer, or source update."""
import json
import torch
from evaluate_experiment import clean_state_dict
from experiments.star_encoder_transfer.model import AdaIR as Source
from experiments.multiscale_tksa.data import FiveTaskDataset,TASK_IDS
from experiments.star_encoder.data import select_indices
from experiments.star_encoder.validation import fp32_evaluation,tensor_metrics
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR,PREFIX
from .runtime import data_args,load_payload,check_initialization,initialization_path


@torch.inference_mode()
def run(cfg,device='cuda'):
    if check_initialization(cfg):return initialization_path(cfg)
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Source changed')
    torch.manual_seed(cfg['seed']);torch.set_num_threads(2)
    state=clean_state_dict(load_payload(cfg['source_checkpoint']))
    reference=Source(configuration='star_encoder_transfer_l2_joint').eval().requires_grad_(False).to(device)
    reference.load_state_dict(state)
    model=AdaIR(configuration=PREFIX+cfg['arm'],source_state=state).eval().to(device)
    data=FiveTaskDataset(data_args(cfg,'validation'))
    indices=select_indices(data,{t:cfg['init_audit_per_task'] for t in TASK_IDS},'bottleneck-afem-init-v1')
    records=[]
    with fp32_evaluation(reference,model):
        for index in indices:
            meta,x,y=data[index];x,y=x[None].to(device),y[None].to(device)
            expected=reference(x.float()).float();actual=model(x.float()).float()
            base=tensor_metrics(expected,y)[0];score=tensor_metrics(actual,y)[0]
            records.append(dict(task=TASK_NAMES[int(meta[1])],image=str(meta[0]),source_psnr=base,
                current_psnr=score,delta_psnr=score-base,max_output_error=float((actual-expected).abs().max())))
    deltas={TASK_NAMES[t]:sum(r['delta_psnr'] for r in records if r['task']==TASK_NAMES[t])/
            sum(r['task']==TASK_NAMES[t] for r in records) for t in TASK_IDS}
    maximum=max(r['max_output_error'] for r in records)
    passed=maximum<=cfg['init_max_output_error'] and min(deltas.values())>=-cfg['init_task_tolerance']
    summary=dict(study_fingerprint=cfg['study_fingerprint'],passed=passed,records=records,
        max_output_error=maximum,task_delta_psnr=deltas,parameters=model.parameter_summary(),
        note='Initialization-only FP32 audit; no fitting/backward/optimizer; fixed training-side holdout, '
             'not standard test images. Native source Fre1/2/3/latent/Star/TKSA are unchanged.')
    atomic_json(initialization_path(cfg),summary)
    print('Identity initialization audit: '+json.dumps(dict(passed=passed,max_output_error=maximum,task_delta_psnr=deltas)),flush=True)
    if not passed:raise RuntimeError('Identity insertion audit failed; formal training NOT started. Inspect '+str(initialization_path(cfg)))
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Source changed')
    return initialization_path(cfg)
