"""Offline direct GT training from the explicitly accepted best fitting state."""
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
from experiments.adaptive_kernel.run import report
from utils.evaluation_progress import atomic_json
from .runtime import (ROOT,DEFAULT_FIT,DEFAULT_FIT_CONFIG,inspect_fit,configuration,
                      validate_configuration,native_checkpoint,peak_rates)
from .model import ARMS


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='stage-adaptir-joint-v1')
    p.add_argument('--fit-checkpoint',type=Path,default=DEFAULT_FIT)
    p.add_argument('--fit-configuration',type=Path,default=DEFAULT_FIT_CONFIG)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['spectral'])
    p.add_argument('--phase',choices=('train','evaluate','report'),default='train')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--backbone-lr',type=float,default=2e-5)
    p.add_argument('--new-module-lr',type=float,default=1e-4)
    p.add_argument('--warmup-epochs',type=int,default=1)
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--num-workers',type=int,default=2)
    p.add_argument('--which',nargs='+',choices=('best','last'),default=['best','last'])
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--dry-run',action='store_true')
    return p


def resume_status(cfg):
    folder=ROOT/'experiment_checkpoints'/cfg['run_name'];last=folder/'last.ckpt'
    bests=list(folder.glob('best-balanced-*.ckpt'))
    if len(bests)>1:raise RuntimeError('Multiple best checkpoints')
    paths=([last] if last.exists() else [])+bests
    if not paths:
        if list(folder.glob('*.ckpt')):raise RuntimeError('Unrecognized checkpoint')
        return None,False
    rows=[]
    for path in paths:
        _,epoch=native_checkpoint(path,cfg);rows.append((epoch,path==last,path))
    epoch,_,path=max(rows)
    return path,epoch==cfg['epochs']


def training_command(path,resume=None):
    cmd=[sys.executable,'-u','-m','experiments.stage_adaptir_joint.train','--study-config',str(path)]
    if resume:cmd+=['--resume',str(resume)]
    return cmd


def evaluation_commands(args,cfg):
    folder=ROOT/'experiment_checkpoints'/cfg['run_name'];commands=[]
    for which in args.which:
        paths=list(folder.glob('best-balanced-*.ckpt')) if which=='best' else [folder/'last.ckpt']
        if len(paths)!=1 or not paths[0].is_file():raise RuntimeError(f'Expected one {which}: {folder}')
        _,epoch=native_checkpoint(paths[0],cfg)
        commands.append([sys.executable,'-u','-m','experiments.stage_adaptir_joint.evaluate','--ckpt',str(paths[0]),
            '--data-root',str(args.data_root.resolve()),'--output-root',str(Path(cfg['report_directory']).parent/'evaluations'),
            '--result-name',f'{cfg["arm"]}-{which}-epoch{epoch:03d}-full-test',
            '--tasks','enhance','denoise','derain','dehaze','deblur','--denoise-sigmas','25','--seed','0',
            '--max-images','0','--save-images','--resume-evaluation',
            '--tile-size','256','--tile-overlap','32','--tile-tasks','deblur','--tile-batch-size','1'])
    return commands


def main():
    args=parser().parse_args()
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs<1 or args.num_workers<0
        or args.warmup_epochs<0 or args.warmup_epochs>args.epochs
        or len(set(args.arms))!=len(args.arms) or len(set(args.which))!=len(args.which)):
        raise ValueError('Invalid tag/budget/warmup/duplicates')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.backbone_lr,args.new_module_lr)):
        raise ValueError('Positive finite learning rates required')
    root=ROOT/'experiment_results/stage_adaptir_joint'/args.tag;jobs=[]
    inspection=inspect_fit(args.fit_checkpoint,args.fit_configuration) if args.phase=='train' else None
    for arm in args.arms:
        path=root/arm/'configuration.json'
        if args.phase in ('evaluate','report'):
            if not path.is_file():raise FileNotFoundError(path)
            cfg=json.loads(path.read_text());validate_configuration(cfg)
        else:
            cfg=configuration(args,arm,inspection)
            if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Joint recipe changed; use a new tag')
        resume,complete=(None,False) if args.phase!='train' else resume_status(cfg)
        commands=(evaluation_commands(args,cfg) if args.phase=='evaluate' else
                  [training_command(path,resume)] if args.phase=='train' and not complete else [])
        print(arm+': '+json.dumps(dict(epochs=cfg['epochs'],complete=complete,fit_best_step=cfg['fit_selected_step'],
            fit_last_step=cfg['fit_last_step'],failed_fit_gate_accepted=True,teacher_fitting=False,
            loss='GT RGB L1',all_unfrozen=True,peak_rates=peak_rates(cfg),warmup_updates=cfg['warmup_updates'])),flush=True)
        for command in commands:print(shlex.join(command),flush=True)
        jobs.append((cfg,path,commands))
    del inspection
    if args.dry_run:
        print('Dry run: inspected existing metadata/weights only; NO writes, fitting, inference or training.',flush=True);return
    if args.phase=='report':report(root,args.arms);return
    root.mkdir(parents=True,exist_ok=True)
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,commands in jobs:
            if args.phase=='train':atomic_json(path,cfg)
            for command in commands:ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)
        if args.phase=='train':report(root,args.arms)


if __name__=='__main__':main()
