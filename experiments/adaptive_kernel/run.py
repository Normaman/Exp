"""Offline AFEM-inspired replacement + matched dynamic control. No original run."""
import argparse
import fcntl
import gc
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json
from .runtime import (ROOT,DEFAULT_SOURCE,configuration,validate_configuration,check_prepared,
                      native_checkpoint)
from .model import ARMS


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='adaptive-kernel-v1')
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--phase',choices=('prepare','train','evaluate','report'),default='train')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--lr',type=float,default=5e-6);p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--prepare-max-steps',type=int,default=1024)
    p.add_argument('--prepare-lr',type=float,default=1e-4)
    p.add_argument('--init-tolerance',type=float,default=.15)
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
    candidates=([last] if last.exists() else [])+bests
    if not candidates:
        if list(folder.glob('*.ckpt')):raise RuntimeError('Unrecognized checkpoints')
        return None,False
    rows=[]
    for path in candidates:
        cp,epoch=native_checkpoint(path,cfg)
        if len(cp.get('optimizer_states',[]))!=1:raise RuntimeError('Missing AdamW optimizer')
        rates={g['name']:g['lr'] for g in cp['optimizer_states'][0]['param_groups']}
        if rates!=dict(main_backbone=cfg['backbone_lr'],frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr']):
            raise RuntimeError('Saved LR changed')
        rows.append((epoch,path==last,path))
    epoch,_,path=max(rows)
    return path,epoch==cfg['epochs']


def training_command(path,resume=None):
    command=[sys.executable,'-u','-m','experiments.adaptive_kernel.train','--study-config',str(path)]
    if resume:command+=['--resume',str(resume)]
    return command


def evaluation_commands(args,cfg):
    folder=ROOT/'experiment_checkpoints'/cfg['run_name'];commands=[]
    for which in args.which:
        paths=list(folder.glob('best-balanced-*.ckpt')) if which=='best' else [folder/'last.ckpt']
        if len(paths)!=1 or not paths[0].is_file():raise RuntimeError(f'Expected one {which}: {folder}')
        _,epoch=native_checkpoint(paths[0],cfg)
        commands.append([sys.executable,'-u','-m','experiments.adaptive_kernel.evaluate','--ckpt',str(paths[0]),
            '--data-root',str(args.data_root.resolve()),'--output-root',str(Path(cfg['report_directory']).parent/'evaluations'),
            '--result-name',f'{cfg["arm"]}-{which}-epoch{epoch:03d}-full-test',
            '--tasks','enhance','denoise','derain','dehaze','deblur','--denoise-sigmas','25','--seed','0',
            '--max-images','0','--save-images','--resume-evaluation',
            '--tile-size','256','--tile-overlap','32','--tile-tasks','deblur','--tile-batch-size','1'])
    return commands


def report(root,arms):
    for arm in arms:
        folder=root/arm;files=sorted(folder.glob('full-validation-*.json'))
        print(f'\n{arm}: {len(files)} saved full-image validations')
        if files:
            values=[(p,json.loads(p.read_text())) for p in files]
            path,best=max(values,key=lambda v:v[1]['score'])
            print('Best full-image epoch:',best['epoch'],'file:',path)
            print(json.dumps(dict(metrics=best['metrics']['current'],delta_vs_source=best['delta_vs_source']),ensure_ascii=False))
        if (folder/'reports.log').exists():print((folder/'reports.log').read_text())


def main():
    args=parser().parse_args()
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs<1 or args.num_workers<0 or args.prepare_max_steps<0
        or len(set(args.arms))!=len(args.arms) or len(set(args.which))!=len(args.which)):
        raise ValueError('Invalid tag/budget/duplicate selection')
    if any(not math.isfinite(v) or v<=0 for v in
           (args.lr,args.backbone_lr,args.new_module_lr,args.prepare_lr,args.init_tolerance)):
        raise ValueError('Positive finite rates/tolerance required')
    root=ROOT/'experiment_results/adaptive_kernel'/args.tag;jobs=[]
    for arm in args.arms:
        path=root/arm/'configuration.json'
        if args.phase in ('evaluate','report'):
            if not path.is_file():raise FileNotFoundError(path)
            cfg=json.loads(path.read_text());validate_configuration(cfg)
        else:
            cfg=configuration(args,arm)
            if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Recipe changed; use a new tag')
        resume,complete=(None,False) if args.phase in ('evaluate','report') else resume_status(cfg)
        commands=(evaluation_commands(args,cfg) if args.phase=='evaluate' else
                  [training_command(path,resume)] if args.phase=='train' and not complete else [])
        print(arm+': '+json.dumps(dict(epochs=cfg['epochs'],complete=complete,target='fre3',loss='L1 only',
            common_migration=True,no_baseline_training=True)),flush=True)
        for command in commands:print(shlex.join(command),flush=True)
        jobs.append((cfg,path,complete,commands))
    if args.dry_run:
        print('Dry run only: no file creation, fitting, inference or training.',flush=True);return
    if args.phase=='report':report(root,args.arms);return
    root.mkdir(parents=True,exist_ok=True)
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,complete,commands in jobs:
            if args.phase in ('prepare','train'):
                atomic_json(path,cfg)
                if not complete and not check_prepared(cfg):
                    ensure_gpu_idle()
                    from .prepare import run
                    run(cfg);gc.collect()
                    import torch
                    torch.cuda.empty_cache()
            for command in commands:ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)
        if args.phase=='train':report(root,args.arms)


if __name__=='__main__':main()
