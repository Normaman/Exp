"""Read-only diagnostics of a failed/prepared Star encoder transfer.

Kept outside the signed training package so adding diagnostics does not change
the existing fitting recipe or invalidate its resume state. No optimizer runs.
"""
import argparse
from pathlib import Path
import json
import torch
from evaluate_experiment import clean_state_dict
from experiments.soft_tksa.model import AdaIR as Source
from experiments.star_encoder.model import AdaIR
from experiments.star_encoder.data import dataset_args, select_indices
from experiments.star_encoder.validation import fp32_evaluation, tensor_metrics
from experiments.multiscale_tksa.data import FiveTaskDataset, TASK_IDS
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('experiment_results/star_encoder/star-encoder-v1/star/configuration.json'))
    parser.add_argument('--per-task',type=int,default=1)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.per_task < 1:
        raise ValueError('per-task must be positive')
    cfg = json.loads(args.config.read_text())
    if cfg['arm'] == 'control':
        raise ValueError('Choose a replacement arm')
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Source changed')
    saved = torch.load(Path(cfg['report_directory'])/'preparation/fit-last.pt',map_location='cpu',weights_only=False,mmap=True)
    if saved['study_fingerprint'] != cfg['study_fingerprint']:
        raise RuntimeError('Fitting configuration changed')
    torch.manual_seed(cfg['seed'])
    source = Source(configuration='soft_tksa_soft').eval()
    source.load_state_dict(clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True)))
    model = AdaIR(configuration='star_encoder_'+cfg['arm']).eval()
    model.load_state_dict(saved['best_state'])
    fitted = {n:model.get_submodule(n) for n in model.targets}
    original = {n:source.get_submodule(n) for n in model.targets}
    def scope(selected):
        for name in model.targets:
            stage,index = name.split('.')
            getattr(model,stage)[int(index)] = fitted[name] if name in selected else original[name]
    dataset = FiveTaskDataset(dataset_args(cfg,'validation'))
    indices = select_indices(dataset,{t:args.per_task for t in TASK_IDS},'star-encoder-initialization-v1')
    records = []
    with fp32_evaluation(source,model):
        for index in indices:
            scope(set(model.targets))
            metadata,x,y = dataset[index]; x,y = x[None],y[None]
            teacher_io, student_inputs = {}, {}
            handles = []
            for name in model.targets:
                def capture_teacher(module,inputs,out,name=name):
                    teacher_io[name] = (inputs[0].detach(),out.detach())
                def capture_student(module,inputs,name=name):
                    student_inputs[name] = inputs[0].detach()
                handles.append(original[name].register_forward_hook(capture_teacher))
                handles.append(fitted[name].register_forward_pre_hook(capture_student))
            try:
                expected = source(x); native = model(x)
            finally:
                for handle in handles:
                    handle.remove()
            base_psnr = tensor_metrics(expected,y)[0]
            row = dict(task=TASK_NAMES[int(metadata[1])],image=str(dataset.sample_ids[index]['clean_id']),
                       source_psnr=base_psnr,native_delta=tensor_metrics(native,y)[0]-base_psnr,block_errors={})
            for name,(inp,target) in teacher_io.items():
                local = fitted[name](inp)
                row['block_errors'][name] = dict(
                    teacher_input_residual_nmse=float((local-target).square().mean()/(target-inp).square().mean().clamp_min(1e-6)),
                    cascade_input_relative_mse=float((student_inputs[name]-inp).square().mean()/inp.square().mean().clamp_min(1e-6)))
            for label,prefix in (('only_enc1','encoder_level1.'),('only_enc2','encoder_level2.')):
                scope({n for n in model.targets if n.startswith(prefix)})
                row[label+'_delta'] = tensor_metrics(model(x),y)[0]-base_psnr
            scope(set(model.targets)); records.append(row)
            print(json.dumps(row,ensure_ascii=False),flush=True)
    output = args.output or Path(cfg['report_directory'])/'preparation/transfer-audit.json'
    atomic_json(output,dict(study_fingerprint=cfg['study_fingerprint'],fitted_checkpoint_step=saved['step'],
        evaluated_state='best_state selected by worst task delta; not necessarily last step',records=records,
        note='Training-side validation crops, CPU FP32, no updates. Restoring stages is an intervention, not a separately trained ablation.'))


if __name__ == '__main__':
    main()
