"""Offline new study; default only improved spectral+FFT arm. No auto launch."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
from experiments.official_msfn.run import ensure_gpu_idle
from .model import ARMS
from .runtime import ROOT,DEFAULT_SOURCE,inspect_source,configuration,save_configuration


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='structure-recovery-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['spectral_fft'])
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--backbone-lr',type=float,default=5e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--recovery-lr',type=float,default=1e-4)
    p.add_argument('--fft-weight',type=float,default=.01,
        help='Weight on reference128-scaled FFT L1; ALL tasks; .01 fine-tuning default, .1 released scratch convention')
    p.add_argument('--width',type=int,default=24)
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--num-workers',type=int,default=2)
    p.add_argument('--phase',choices=('train','prepare','report'),default='train')
    p.add_argument('--dry-run',action='store_true')
    return p


def configurations(args):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag) or not args.arms or len(set(args.arms))!=len(args.arms):
        raise ValueError('Simple tag and unique arms required')
    if args.epochs<1 or args.width<4 or args.num_workers<0:raise ValueError('Invalid dimensions/budget')
    if any(not math.isfinite(v) or v<=0 for v in
           (args.lr,args.backbone_lr,args.new_module_lr,args.recovery_lr,args.fft_weight)):
        raise ValueError('Finite positive rates/FFT weight required; use *_l1 for zero FFT')
    inspection=inspect_source(args.source)
    return [configuration(args,arm,inspection) for arm in args.arms]


def main():
    args=parser().parse_args()
    for cfg in configurations(args):
        path=Path(cfg['report_directory'])/'configuration.json'
        command=[sys.executable,'-u','-m','experiments.structure_recovery.train','--study-config',str(path)]
        print(shlex.join(command),flush=True)
        print(json.dumps({k:cfg[k] for k in ('arm','epochs','patch_size','samples_per_epoch','batch_size',
            'accumulate_grad_batches','fft_weight','fft_normalization','scope')}),flush=True)
        if args.dry_run:continue
        if args.phase=='report':
            for p in sorted(path.parent.glob('full-validation-*.json')):
                row=json.loads(p.read_text());print(p.name,row['score'],row['delta_vs_source'])
            continue
        if args.phase=='train':ensure_gpu_idle()
        path.parent.mkdir(parents=True,exist_ok=True)
        with (path.parent/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);save_configuration(path,cfg)
            if args.phase=='train':subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
