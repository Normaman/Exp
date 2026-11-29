"""Offline improved-only queue: bounded migration -> joint restoration training."""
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
from experiments.star_encoder.run import report
from utils.evaluation_progress import atomic_json
from .runtime import (ROOT,DEFAULT_SOURCE,configuration,validate_configuration,
                      native_checkpoint,check_prepared)
from .model import ARMS


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='structure-guided-decoder-v1')
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['joint'])
    p.add_argument('--phase',choices=('prepare','train','evaluate','report'),default='train')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--lr',type=float,default=5e-6);p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--structure-weight',type=float,default=.01)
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
    if len(bests)>1:raise RuntimeError('Multiple best checkpoints; inspect before continuing')
    candidates=([last] if last.exists() else [])+bests
    if not candidates:
        if list(folder.glob('*.ckpt')):raise RuntimeError('Unrecognized checkpoint files')
        return None,False
    checked=[]
    for path in candidates:
        cp,epoch=native_checkpoint(path,cfg)
        if cp.get('validated_epoch')!=epoch:raise RuntimeError('Incomplete validation checkpoint')
        if not 1<=epoch<=cfg['epochs']:raise RuntimeError('Saved epoch outside budget')
        rates={g['name']:g['lr'] for g in cp['optimizer_states'][0]['param_groups']}
        expected=dict(main_backbone=cfg['backbone_lr'],frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'])
        if rates!=expected:raise RuntimeError('Saved grouped LR differs')
        checked.append((epoch,path==last,path))
    epoch,_,path=max(checked)
    return path,epoch==cfg['epochs']


def training_command(path,resume=None):
    command=[sys.executable,'-u','-m','experiments.structure_guided_decoder.train','--study-config',str(path)]
    if resume:command+=['--resume',str(resume)]
    return command


def evaluation_commands(args,cfg):
    directory=ROOT/'experiment_checkpoints'/cfg['run_name'];commands=[]
    for which in args.which:
        files=list(directory.glob('best-balanced-*.ckpt')) if which=='best' else [directory/'last.ckpt']
        if len(files)!=1 or not files[0].is_file():raise RuntimeError(f'Expected one {which}: {directory}')
        _,epoch=native_checkpoint(files[0],cfg)
        commands.append([sys.executable,'-u','-m','experiments.structure_guided_decoder.evaluate',
            '--ckpt',str(files[0]),'--data-root',str(args.data_root.resolve()),
            '--output-root',str(Path(cfg['report_directory']).parent/'evaluations'),
            '--result-name',f'{cfg["arm"]}-{which}-epoch{epoch:03d}-full-test',
            '--tasks','enhance','denoise','derain','dehaze','deblur','--denoise-sigmas','25','--seed','0',
            '--max-images','0','--save-images','--resume-evaluation',
            '--tile-size','256','--tile-overlap','32','--tile-tasks','deblur','--tile-batch-size','1'])
    return commands


def main():
    args=parser().parse_args()
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs<1
            or len(set(args.arms))!=len(args.arms) or len(set(args.which))!=len(args.which)):
        raise ValueError('Invalid tag/epoch budget/duplicate arm')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.backbone_lr,args.new_module_lr,args.prepare_lr,args.init_tolerance)):
        raise ValueError('Rates/tolerance must be finite and positive')
    if not math.isfinite(args.structure_weight) or args.structure_weight<0 or min(args.num_workers,args.prepare_max_steps)<0:
        raise ValueError('Invalid supervision/migration/worker setting')
    output=ROOT/'experiment_results/structure_guided_decoder'/args.tag
    jobs=[]
    for arm in args.arms:
        path=output/arm/'configuration.json'
        if args.phase in ('evaluate','report'):
            if not path.is_file():raise FileNotFoundError(path)
            cfg=json.loads(path.read_text());validate_configuration(cfg)
        else:
            cfg=configuration(args,arm)
            if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Recipe changed; use a new tag')
        resume,complete=(None,False) if args.phase in ('evaluate','report') else resume_status(cfg)
        if args.phase=='evaluate':commands=evaluation_commands(args,cfg)
        elif args.phase=='train' and not complete:commands=[training_command(path,resume)]
        else:commands=[]
        print(f'{arm}: '+json.dumps(dict(no_baseline_training=True,epochs=cfg["epochs"],
            structure_weight=cfg['structure_weight'],migration_max_steps=cfg['prepare_max_steps'],complete=complete)),flush=True)
        for command in commands:print(shlex.join(command),flush=True)
        jobs.append((cfg,path,resume,complete,commands))
    if args.dry_run:
        print('Dry run only: no output files, inference, fitting or training.',flush=True);return
    if args.phase=='report':report(output,args.arms);return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,resume,complete,commands in jobs:
            if args.phase in ('prepare','train'):
                atomic_json(path,cfg)
                if not complete and not check_prepared(cfg):
                    ensure_gpu_idle()
                    from .prepare import run
                    run(cfg)
                    # Preparation models were local to run(); free their
                    # allocator cache before the independent training process.
                    import gc,torch
                    gc.collect();torch.cuda.empty_cache()
            for command in commands:
                ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)
        if args.phase=='train':report(output,args.arms)


if __name__=='__main__':main()
