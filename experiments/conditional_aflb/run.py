"""Plan isolated A--F experiments, from scratch or explicit matched transfer."""
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import torch

from .data import inventory,split_records,RestorationDataset
from .model import ARMS
from .runtime import ROOT,configuration,digest,atomic_json


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root',type=Path,required=True,help='Explicit Train root; NO automatic reduced-data fallback')
    p.add_argument('--tag',default='conditional-aflb-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['joint'])
    p.add_argument('--epochs',type=int,default=150)
    p.add_argument('--until-epoch',type=int,default=None,
                   help='Execution boundary only: stop this invocation after this complete epoch, preserving total LR horizon/recipe')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--accumulate',type=int,default=8,help='Effective batch defaults to32')
    p.add_argument('--patch-size',type=int,default=128)
    p.add_argument('--num-workers',type=int,default=4)
    p.add_argument('--noise-sigmas',nargs='+',type=int,choices=(15,25,50),default=[15,25,50])
    p.add_argument('--validation-fraction',type=float,default=0.,help='0 uses ALL training images, last-only; positive fraction makes TRAIN-side holdout')
    p.add_argument('--max-train-samples',type=int,default=0,help='0=full virtual epoch; positive value is explicitly a capped pilot')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--init-backbone',type=Path,help='Explicit ORIGINAL AdaIR checkpoint; shared bounded B-style fitting before replacement training')
    p.add_argument('--accepted-preparation',type=Path,help='Explicit accepted tensor artifact; bypasses refitting but preserves original failed-gate provenance')
    p.add_argument('--backbone-lr',type=float,default=None)
    p.add_argument('--new-module-lr',type=float,default=None)
    p.add_argument('--fit-steps',type=int,default=1024,help='Maximum shared initialization fitting updates, NOT restoration epochs')
    p.add_argument('--fit-every',type=int,default=128)
    p.add_argument('--fit-lr',type=float,default=1e-3)
    p.add_argument('--fit-feature-weight',type=float,default=.05,help='Student-rollout stage alignment weight; RGB teacher matching has weight1')
    p.add_argument('--fit-tolerance',type=float,default=.15,help='Maximum per-task crop PSNR loss versus source before formal training')
    p.add_argument('--min-lr',type=float,default=1e-6)
    p.add_argument('--optimizer',choices=('adam','adamw'),default='adam')
    p.add_argument('--weight-decay',type=float,default=0.)
    p.add_argument('--schedule',choices=('cosine','constant'),default='cosine')
    p.add_argument('--warmup-epochs',type=int,default=15)
    p.add_argument('--fft-weight',type=float,default=.1,help='Only F/joint_fft; reference128 FFT-L1 convention, not FFL')
    p.add_argument('--max-width',type=int,default=64)
    p.add_argument('--window',type=int,default=8)
    p.add_argument('--row-chunk',type=int,default=32)
    p.add_argument('--activation-checkpoint',action='store_true')
    p.add_argument('--clip-grad',type=float,default=0.,help='0 disables clipping; nonfinite gradients always fail')
    p.add_argument('--audit-per-task',type=int,default=8,help='Every5 epochs, condition interventions on this many validation crops per noise level/rain task')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--output-root',type=Path,default=ROOT/'experiment_results/conditional_aflb')
    p.add_argument('--resume',action='store_true',help='Restore complete-epoch optimizer/RNG checkpoints, not weights-only')
    p.add_argument('--dry-run',action='store_true',help='Inventory + recipes only; NO model/GPU initialization/writes/training')
    # Last explicit switch wins, so the wrapper's safe default can be overridden.
    p.add_argument('--prepare-only',dest='prepare_only',action='store_true',help='Bounded shared migration only, NEVER formal restoration training')
    p.add_argument('--train-after-prepare',dest='prepare_only',action='store_false',help='Explicitly allow formal training after accepted preparation')
    p.set_defaults(prepare_only=False)
    return p


def validate_args(args):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag):raise ValueError('Simple ASCII tag required')
    if not args.arms or len(set(args.arms))!=len(args.arms):raise ValueError('Unique arms required')
    if min(args.epochs,args.batch_size,args.accumulate,args.row_chunk)<1 or args.num_workers<0:
        raise ValueError('Positive training sizes and nonnegative workers required')
    if args.patch_size<8 or args.patch_size%8 or args.window<2 or args.window%2 or args.max_width<4:
        raise ValueError('Patch multiple8, even window>=2, width>=4 required')
    if not 0<=args.warmup_epochs<args.epochs:raise ValueError('Warmup must be shorter than training')
    if not 0<=args.validation_fraction<1 or args.max_train_samples<0:raise ValueError('Invalid split/sample cap')
    if any(not math.isfinite(x) or x<0 for x in (args.lr,args.min_lr,args.weight_decay,args.fft_weight,args.clip_grad)):
        raise ValueError('Finite nonnegative optimizer/loss values required')
    if args.lr<=0 or args.min_lr>args.lr or args.fft_weight<=0:raise ValueError('Positive LR/FFT weight and min<=peak required')
    if args.seed<0:raise ValueError('Nonnegative seed required')
    if args.until_epoch is not None and not 1<=args.until_epoch<=args.epochs:
        raise ValueError('Execution boundary must be within total epoch horizon')
    if args.audit_per_task<0:raise ValueError('Nonnegative audit count required')
    if args.init_backbone is not None:
        if not args.init_backbone.is_file():raise FileNotFoundError(args.init_backbone)
        if args.validation_fraction<=0:raise ValueError('Transfer requires a TRAIN-side holdout for initialization diagnostics')
        if min(args.fit_steps,args.fit_every)<1:raise ValueError('Positive bounded fitting sizes required')
        if not math.isfinite(args.fit_lr) or args.fit_lr<=0 or not math.isfinite(args.fit_tolerance) or args.fit_tolerance<0:
            raise ValueError('Finite positive fit LR and nonnegative tolerance required')
        if not math.isfinite(args.fit_feature_weight) or args.fit_feature_weight<0:
            raise ValueError('Finite nonnegative fitting feature weight required')
    elif args.backbone_lr is not None or args.new_module_lr is not None:
        raise ValueError('Separate transfer learning rates require --init-backbone')
    for value in (args.backbone_lr,args.new_module_lr):
        if value is not None and (not math.isfinite(value) or value<=0):raise ValueError('Positive finite group learning rates required')
    if args.prepare_only and args.init_backbone is None:raise ValueError('--prepare-only requires --init-backbone')
    if args.accepted_preparation is not None:
        if args.init_backbone is None:raise ValueError('Accepted preparation also requires its original --init-backbone')
        if args.prepare_only:raise ValueError('Already-fitted artifact: use --train-after-prepare, not --prepare-only')
        if not args.accepted_preparation.is_file():raise FileNotFoundError(args.accepted_preparation)
        if any(arm in ('baseline','mask_control') for arm in args.arms):
            raise ValueError('Accepted replacement modules do not apply to original AFLB arms')


def ensure_gpu_idle():
    # Refuse to launch on top of active compute jobs; never stop a process.
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                          capture_output=True,text=True,check=True)
    pids=[int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
    others=[pid for pid in pids if pid!=os.getpid()]
    if others:raise RuntimeError(f'GPU compute processes already present: {others}; no process was stopped')


def main():
    args=parser().parse_args();validate_args(args)
    records,summary=inventory(args.train_root,args.noise_sigmas)
    train,val=split_records(records,args.validation_fraction,args.seed)
    dataset=RestorationDataset(train,args.patch_size,args.seed)
    draws=min(len(dataset),args.max_train_samples) if args.max_train_samples else len(dataset)
    split=digest(dict(train=train,validation=val))
    jobs=[configuration(args,arm,summary,split,draws) for arm in args.arms]
    print(json.dumps(dict(inventory=summary,train_conditions=dict(Counter(r['task'] for r in train)),
        validation_conditions=dict(Counter(r['task'] for r in val)),virtual_epoch=len(dataset),
        used_draws=draws,microbatches=math.ceil(draws/args.batch_size),
        optimizer_updates=math.ceil(draws/(args.batch_size*args.accumulate)),
        pilot=bool(args.max_train_samples),total_epoch_horizon=args.epochs,
        invocation_until_epoch=args.until_epoch or args.epochs,
        execution_mode='prepare_only' if args.prepare_only else 'restoration_training'),ensure_ascii=False,indent=2),flush=True)
    for cfg in jobs:print(json.dumps(cfg,ensure_ascii=False,indent=2),flush=True)
    if args.patch_size==128:
        print('WARNING: current original MGB has h//128=0 at all three Fre scales for patch128. '
              'A preserves this behavior; do not attribute gains solely to the proposed mechanism '
              'without a separately checked nonempty-mask control (arm=mask_control).',flush=True)
    if args.dry_run:return
    device=torch.device(args.device)
    if device.type=='cuda':
        ensure_gpu_idle()
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; nothing trained')
    if device.type=='cpu' and args.precision!='32-true':raise ValueError('CPU requires --precision32-true')
    directory=args.output_root/args.tag
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=dict(summary=summary,training=train,validation=val,split_sha256=split)
        path=directory/'data_manifest.json'
        if path.exists() and json.loads(path.read_text())!=manifest:raise RuntimeError('Changed training/validation manifest')
        atomic_json(path,manifest)
        if args.prepare_only:
            from .transfer import original_state,prepare
            cfg=jobs[0]
            prepare(cfg,train,val,directory/'preparation',device,original_state(cfg))
            print('Preparation finished. NO formal training launched. Use --train-after-prepare explicitly.',flush=True)
            return
        from .train import run
        for cfg in jobs:run(cfg,train,val,directory/cfg['arm'],device,args.resume,until_epoch=args.until_epoch)


if __name__=='__main__':main()
