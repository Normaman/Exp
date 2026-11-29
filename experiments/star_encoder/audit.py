"""Read-only initialization audit; no optimizer or parameter updates."""
from pathlib import Path
import torch
from evaluate_experiment import clean_state_dict
from experiments.soft_tksa.model import AdaIR as Source
from experiments.multiscale_tksa.data import FiveTaskDataset, TASK_IDS
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .data import dataset_args, select_indices
from .model import AdaIR
from .validation import fp32_evaluation, tensor_metrics


def run(cfg, device='cpu'):
    torch.manual_seed(cfg['seed']); device = torch.device(device)
    state = clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True))
    donor = Source(configuration='soft_tksa_soft').to(device).eval(); donor.load_state_dict(state)
    student = AdaIR(configuration='star_encoder_'+cfg['arm']).to(device).eval(); student.load_state_dict(state,strict=False)
    dataset = FiveTaskDataset(dataset_args(cfg,'validation'))
    indices = select_indices(dataset,{t:1 for t in TASK_IDS},'star-encoder-initialization-v1')
    captures = {}; handles = []
    for name in student.targets:
        def capture(module,args,out,name=name): captures[name] = (args[0].detach(),out.detach())
        handles.append(donor.get_submodule(name).register_forward_hook(capture))
    records = []
    try:
        with fp32_evaluation(donor,student):
            for index in indices:
                meta,x,y = dataset[index]; x,y = x[None].to(device),y[None].to(device)
                expected = donor(x); actual = student(x)
                base = tensor_metrics(expected,y)[0]; value = tensor_metrics(actual,y)[0]
                features = {}
                for name,(inp,out) in captures.items():
                    changed = student.get_submodule(name)(inp)
                    features[name] = dict(output_rms=float(out.square().mean().sqrt()),
                        difference_rms=float((changed-out).square().mean().sqrt()),
                        residual_relative_mse=float((changed-out).square().mean()/(out-inp).square().mean().clamp_min(1e-6)))
                row = dict(task=TASK_NAMES[int(meta[1])],image=str(dataset.sample_ids[index]['clean_id']),
                           source_psnr=base,untrained_psnr=value,delta=value-base,block_io=features)
                print(row,flush=True); records.append(row)
    finally:
        for handle in handles: handle.remove()
    result = dict(study_fingerprint=cfg['study_fingerprint'],arm=cfg['arm'],records=records,
        parameters=sum(p.numel() for p in student.parameters()),
        source_parameters=sum(p.numel() for p in donor.parameters()),
        note='One fixed training-side validation crop/task; untrained pure replacement, no fitting/training; not a benchmark.')
    atomic_json(Path(cfg['report_directory'])/'untrained_audit.json',result)
    return result
