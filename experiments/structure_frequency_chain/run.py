"""Offline A/B/AB replacements; one command, NO unchanged-backbone training.

Default: shared bounded train-input fitting then encoder/frequency/joint,
20 epochs each, all active backbone unfrozen, L1 only, constant grouped LRs.
--dry-run performs read-only inspection. --phase prepare only fits/checks.
"""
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
from .runtime import ROOT, DEFAULT_SOURCE, inspect_source, configuration, save_configuration, check


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='structure-frequency-chain-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--lr',type=float,default=1e-5,help='Retained frequency parameters')
    p.add_argument('--backbone-lr',type=float,default=5e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5,help='Existing Star/TKSA/AFEM adapters')
    p.add_argument('--replacement-lr',type=float,default=5e-5,help='New ACE/FAFF-inspired replacements')
    p.add_argument('--prepare-max-steps',type=int,default=1024)
    p.add_argument('--prepare-lr',type=float,default=1e-4)
    p.add_argument('--init-tolerance',type=float,default=.15,help='Maximum task mean PSNR damage at initialization')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--num-workers',type=int,default=2)
    p.add_argument('--phase',choices=('train','prepare','report'),default='train')
    p.add_argument('--dry-run',action='store_true')
    return p


def configurations(args):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag) or len(set(args.arms))!=len(args.arms):
        raise ValueError('Simple tag and unique arms required')
    if args.epochs<1 or args.num_workers<0 or args.prepare_max_steps<0:
        raise ValueError('Positive epochs and nonnegative worker/fitting limits required')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.backbone_lr,args.new_module_lr,args.replacement_lr,args.prepare_lr)):
        raise ValueError('Finite positive LRs required')
    if not math.isfinite(args.init_tolerance) or args.init_tolerance<0:
        raise ValueError('Finite nonnegative tolerance required')
    source=inspect_source(args.source)
    return [configuration(args,a,source) for a in args.arms]


def main():
    args=parser().parse_args()
    for cfg in configurations(args):
        path=Path(cfg['report_directory'])/'configuration.json'
        command=[sys.executable,'-u','-m','experiments.structure_frequency_chain.train','--study-config',str(path)]
        print(shlex.join(command),flush=True)
        print(json.dumps({k:cfg[k] for k in ('arm','source_afem_epoch','epochs','patch_size','samples_per_epoch',
            'backbone_lr','lr','new_module_lr','replacement_lr','prepare_max_steps')}),flush=True)
        if args.dry_run:continue
        if args.phase=='report':
            for file in sorted(path.parent.glob('full-validation-*.json')):
                record=json.loads(file.read_text());print(file.name,record['score'],record['delta_vs_source'])
            continue
        ensure_gpu_idle()
        path.parent.mkdir(parents=True,exist_ok=True)
        with (path.parent/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            save_configuration(path,cfg);check(cfg)
            if args.phase=='prepare':
                from .prepare import run
                run(cfg)
            else:subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
