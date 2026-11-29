"""Independent official-start study: direct structure/compatible/contribution arms."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys

from experiments.structure_matching import run as parent
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .runtime import ROOT,VARIANTS,source_digest,training_data_digest
from .model import ARMS


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='reference-recovery-v2')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['structure','compatible','contribution'])
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--phase',choices=('train','evaluate','all'),default='train')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--lr',type=float,default=5e-6);p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--mix-strength',type=float,default=.25)
    p.add_argument('--mix-updates',type=int,default=384)
    p.add_argument('--contribution-weight',type=float,default=.1)
    p.add_argument('--gradient-cap',type=float,default=.1)
    p.add_argument('--teacher-step',type=float,default=.5)
    p.add_argument('--audit-per-task',type=int,default=2)
    p.add_argument('--official',type=Path,default=ROOT/'ckpt/adair5d.ckpt')
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--tasks',nargs='+',choices=('enhance','denoise','derain','dehaze','deblur'),
                   default=['enhance','denoise','derain','dehaze','deblur'])
    p.add_argument('--dry-run',action='store_true')
    return p


def configuration(args,arm,code,data,official):
    run=f'{args.tag}-{arm}-{args.epochs}-seed20261013'
    cfg=dict(version=2,arm=arm,epochs=args.epochs,run_name=run,
        official=str(args.official.resolve()),official_sha256=official,source_sha256=code,
        training_data_sha256=data,precision=args.precision,lr=args.lr,backbone_lr=args.backbone_lr,
        new_module_lr=args.new_module_lr,
        report_directory=str(ROOT/'experiment_results/reference_recovery'/args.tag/arm),
        mix_strength=args.mix_strength,mix_updates=args.mix_updates,
        contribution_weight=args.contribution_weight if arm=='contribution' else 0.,
        gradient_cap=args.gradient_cap,teacher_step=args.teacher_step,
        audit_per_task=args.audit_per_task,
        recipe='original_profile; batch2/accumulate4; 3072 samples; crop192; seed20261013; val0.1',
        schedule='constant learning rates; reference mix reaches fixed strength in epoch1',
        selection='five family mean delta PSNR without gates or penalties',
        auxiliary='routing-only first-order reconstruction mirror target; gradient norm capped',
        observation='degraded image only at inference',
        source='official AdaIR; original frequency masks/gates retained; no v1 residual module')
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def train_command(cfg,path,resume=None):
    # Same common training recipe; only entry/model/config differ.
    command=parent.train_command({**cfg,'arm':'conv'},path,resume)
    command[3]='experiments.reference_recovery.train'
    command[command.index('--model-variant')+1]=VARIANTS[cfg['arm']]
    return command


def main():
    args=parser().parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag) or args.epochs<1:raise ValueError('Invalid tag/epochs')
    if len(set(args.arms))!=len(args.arms):raise ValueError('Duplicate arms')
    for v in (args.lr,args.backbone_lr,args.new_module_lr,args.contribution_weight,args.teacher_step):
        if not math.isfinite(v) or v<=0:raise ValueError('Rates/weights must be finite and positive')
    if not 0<args.mix_strength<=1 or not 0<args.gradient_cap<=1 or not 1<=args.mix_updates<=384:
        raise ValueError('Mix/cap must be in (0,1], migration must finish within epoch1')
    if args.audit_per_task<1:raise ValueError('Audit samples per task must be positive')
    output=ROOT/'experiment_results/reference_recovery'/args.tag
    code,data,official=source_digest(),training_data_digest(),file_digest(args.official)
    def execute():
        for arm in args.arms:
            cfg=configuration(args,arm,code,data,official)
            path=Path(cfg['report_directory'])/'configuration.json'
            if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Configuration changed; choose a new tag')
            directory=ROOT/'experiment_checkpoints'/cfg['run_name']
            resume,complete=parent.checkpoint_status(cfg,directory)
            if args.phase in ('train','all'):
                command=train_command(cfg,path,resume);print(shlex.join(command),flush=True)
                if not args.dry_run and not complete:
                    atomic_json(path,cfg);ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)
            if args.phase in ('evaluate','all'):
                best=list(directory.glob('best-balanced-*.ckpt'))
                if len(best)!=1:
                    if not args.dry_run:raise SystemExit(f'No unique trained best for {arm}; first run scripts/run_reference_recovery.sh')
                    checkpoint=directory/'best-balanced-<epoch>-<score>.ckpt'
                else:checkpoint=best[0]
                command=[sys.executable,'-u','-m','experiments.reference_recovery.evaluate',
                    '--ckpt',str(checkpoint),'--data-root',str(args.data_root.resolve()),'--output-root',str(output/'evaluations'),
                    '--result-name',arm+'-full','--tasks',*args.tasks,'--seed','0','--max-images','0',
                    '--save-images','--resume-evaluation','--tile-size','256','--tile-overlap','32',
                    '--tile-tasks','deblur','--tile-batch-size','1']
                print(shlex.join(command),flush=True)
                if not args.dry_run:ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)
    if args.dry_run:execute();print('Dry run only; no training, inference or writes.');return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute()


if __name__=='__main__':main()
