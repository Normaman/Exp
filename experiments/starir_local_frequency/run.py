"""Prepare/resume matched full-StarIR studies. Default is a small-data pilot."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
from .model import ARMS
from .runtime import ROOT,source_digest,data_digest,seal,save_configuration,file_digest


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='starir-lf-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['baseline','contribution'])
    p.add_argument('--phase',choices=['prepare','train','report'],default='train')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--seed',type=int,default=20261013)
    p.add_argument('--samples-per-epoch',type=int,default=3072)
    p.add_argument('--patch-size',type=int,default=192)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--accumulation',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--precision',choices=['bf16-mixed','32-true'],default='bf16-mixed')
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--warmup-updates',type=int,default=384)
    p.add_argument('--image-aux-weight',type=float,default=.05)
    p.add_argument('--gain-weight',type=float,default=.01)
    p.add_argument('--train-root',type=Path,default=ROOT/'data_reduced/Train')
    p.add_argument('--list-root',type=Path,default=ROOT/'data_reduced/lists')
    p.add_argument('--init-starir',type=Path,default=None,help='Optional exact PURE StarIR weights, never AdaIR')
    p.add_argument('--dry-run',action='store_true')
    return p


def ensure_idle():
    busy=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if (p/'cwd').resolve()!=ROOT:continue
            args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
        except (OSError,RuntimeError):continue
        if args and 'python' in args[0] and any(a.endswith(('.train','.evaluate','train_experiment.py','evaluate_experiment.py')) for a in args):
            busy.append((p.name,' '.join(args)))
    if busy:raise RuntimeError(f'Project training/evaluation still running; no process stopped: {busy}')


def configurations(a):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.tag):raise ValueError('Use a simple tag')
    if min(a.epochs,a.batch_size,a.accumulation,a.samples_per_epoch)<1 or a.patch_size<32 or a.patch_size%32:
        raise ValueError('Positive budget; patch-size must be a multiple of32')
    if a.workers<0 or a.warmup_updates<0 or len(set(a.arms))!=len(a.arms):raise ValueError('Invalid workers/warmup/arms')
    if a.samples_per_epoch%(a.batch_size*a.accumulation):raise ValueError('Samples must be divisible by effective batch')
    if any(not math.isfinite(v) or v<0 for v in [a.lr,a.image_aux_weight,a.gain_weight]) or a.lr==0:
        raise ValueError('Invalid learning rate/loss weights')
    if a.init_starir and not a.init_starir.is_file():raise FileNotFoundError(a.init_starir)
    common={k:v for k,v in vars(a).items() if k not in ('arms','phase','dry_run')}
    for k in ('train_root','list_root','init_starir'):
        common[k]=str(common[k].resolve()) if common[k] is not None else None
    common.update(version=1,source_sha256=source_digest(),init_sha256=file_digest(a.init_starir) if a.init_starir else None,
        initialization='pure_StarIR' if a.init_starir else 'scratch',
        schedule='linear warmup then constant; no decay/early stop',
        sampling='five families20%; denoise sigma25 only; with replacement',
        updates_per_epoch=a.samples_per_epoch//(a.batch_size*a.accumulation),
        pilot_note='Reduced dataset screening, not official full-data StarIR reproduction or convergence proof')
    common['data_sha256']=data_digest(common)
    jobs=[]
    for arm in a.arms:
        stem=f'{a.tag}-{arm}-seed{a.seed}'
        result=ROOT/'experiment_results/starir_local_frequency'/a.tag/arm
        jobs.append(seal(dict(common,arm=arm,result_dir=str(result),checkpoint_dir=str(ROOT/'experiment_checkpoints'/stem),
            log_dir=str(ROOT/'experiment_logs'/stem))))
    return jobs


def main():
    a=parser().parse_args();jobs=configurations(a)
    for cfg in jobs:
        path=Path(cfg['result_dir'])/'configuration.json'
        command=[sys.executable,'-u','-m','experiments.starir_local_frequency.train','--configuration',str(path)]
        print(shlex.join(command),flush=True)
        print(json.dumps(dict(arm=cfg['arm'],init=cfg['initialization'],epochs=cfg['epochs'],
            microbatches=cfg['samples_per_epoch']//cfg['batch_size'],updates=cfg['updates_per_epoch'],lr=cfg['lr']),indent=2))
        if a.dry_run:continue
        if a.phase=='report':
            for p in sorted(Path(cfg['result_dir']).glob('full-validation-*.json')):
                report=json.loads(p.read_text());print(p.name,report['score'],report['metrics'])
            continue
        if a.phase=='train':ensure_idle()
        path.parent.mkdir(parents=True,exist_ok=True)
        with (path.parent/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            save_configuration(path,cfg)
            if a.phase=='train':subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
