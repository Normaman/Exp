"""Bounded migration probe ONLY: no formal training or accepted preparation.

Checks real source scales on a fixed, small TRAIN-side validation subset;
optionally fits a few TRAIN-only batches on the student's own rollout.
The resulting metrics are diagnostics, never the full initialization gate.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from net.model_original import AdaIR as OriginalAdaIR
from .data import inventory,split_records,RestorationDataset
from .model import AdaIR
from .run import ensure_gpu_idle
from .runtime import atomic_json,atomic_checkpoint,file_digest,code_digest
from .transfer import (FREQUENCY,original_state,copy_backbone,copy_interfaces,
                       zero_condition_heads,fit_batch,task_psnr,module_state,apply_modules)


def subset(records,count):
    groups=defaultdict(list)
    for record in records:groups[record['task']].append(record)
    return [row for task in sorted(groups) for row in groups[task][:count]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root',type=Path,default=Path('data_reduced/Train'))
    p.add_argument('--source',type=Path,default=Path('ckpt/adair5d.ckpt'))
    p.add_argument('--output-dir',type=Path,default=Path('experiment_results/conditional_aflb_audit/transfer-v2-probe'))
    p.add_argument('--device',default='cpu')
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--per-task',type=int,default=2)
    p.add_argument('--seed',type=int,default=20261013)
    p.add_argument('--lr',type=float,default=2e-4)
    args=p.parse_args()
    if args.steps<0 or args.per_task<1:raise ValueError('Nonnegative steps and positive per-task sample count required')
    if (args.output_dir/'report.json').exists():raise FileExistsError('Preserve previous probe; choose a fresh --output-dir')
    device=torch.device(args.device)
    if device.type=='cuda':ensure_gpu_idle()
    else:torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    records,summary=inventory(args.train_root)
    train,val=split_records(records,.1,args.seed)
    chosen_train,chosen_val=subset(train,args.per_task),subset(val,args.per_task)
    train_data=RestorationDataset(chosen_train,128,args.seed,False)
    val_loader=DataLoader(RestorationDataset(chosen_val,128,args.seed,False),batch_size=1,num_workers=0)
    # TRAIN-only center crops are deterministic in this tiny probe; the full
    # preparation uses the normal randomized training augmentation/sampler.
    state=original_state(dict(source_checkpoint=str(args.source),source_sha256=file_digest(args.source)))
    teacher=OriginalAdaIR().to(device).eval();teacher.load_state_dict(state);teacher.requires_grad_(False)
    student=AdaIR(arm='unconditioned').to(device)
    copy_backbone(student,state);zero_condition_heads(student)
    reference=task_psnr(teacher,val_loader,device)
    legacy=task_psnr(student,val_loader,device)
    copy_interfaces(student,state)
    corrected=task_psnr(student,val_loader,device)
    scale_rows={name:dict(source_skip_mean=float(state[name+'.para2'].mean()),
        copied_skip_mean=float(getattr(student,name).skip_scale.detach().mean())) for name in FREQUENCY}
    for name,param in student.named_parameters():
        param.requires_grad_(param.requires_grad and name.startswith(tuple(n+'.' for n in FREQUENCY)) and
                             not name.endswith(('skip_scale','residual_scale')))
    optimizer=torch.optim.Adam([p for p in student.parameters() if p.requires_grad],lr=args.lr)
    losses=[]
    for step in range(args.steps):
        _,image,_=train_data[step%len(chosen_train)]
        parts=fit_batch(student,teacher,image.unsqueeze(0).to(device),optimizer,return_parts=True)
        losses.append(parts)
        print(f'Migration probe {step+1}/{args.steps}: {parts}',flush=True)
    fitted=task_psnr(student,val_loader,device)
    # Check condition-enabled E really shares the corrected initial function.
    joint=AdaIR(arm='joint').to(device).eval();copy_backbone(joint,state)
    apply_modules(joint,module_state(student));zero_condition_heads(joint)
    student.eval();max_difference=0.
    with torch.inference_mode():
        for _,image,_ in val_loader:
            x=image.to(device)
            max_difference=max(max_difference,float((student(x)-joint(x)).abs().max()))
    table={task:dict(source=reference[task]['psnr'],legacy_identity=legacy[task]['psnr'],
        corrected_scales=corrected[task]['psnr'],after_probe=fitted[task]['psnr'],
        after_probe_delta=fitted[task]['psnr']-reference[task]['psnr'],count=reference[task]['count']) for task in reference}
    report=dict(code_sha256=code_digest(),source=str(args.source.resolve()),source_sha256=file_digest(args.source),
        inventory=summary,seed=args.seed,patch=128,device=str(device),training_records=chosen_train,
        validation_records=chosen_val,steps=args.steps,lr=args.lr,feature_weight=.05,scales=scale_rows,
        tasks=table,losses=losses,B_E_max_absolute_difference=max_difference,
        formal_training_started=False,full_initialization_gate_passed=False,
        note='Tiny fixed TRAIN-side crop probe; not full validation/test, not performance evidence or a gate pass. No accepted preparation checkpoint is created.')
    atomic_json(args.output_dir/'report.json',report)
    atomic_checkpoint(args.output_dir/'probe-only.ckpt',dict(modules_state=module_state(student),diagnostic_only=True,
        full_initialization_gate_passed=False,source_sha256=report['source_sha256']))
    print('Migration probe report:',args.output_dir/'report.json',flush=True)
    print(table,flush=True)


if __name__=='__main__':main()
