"""Offline StarIR replacement inside encoder B, matched convolution, window matching, and continuation control."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys

import torch
from experiments.structure_matching.run import train_command as common_command
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.value_source import run as test_helpers
from experiments.value_source_resume import validate_best_bookkeeping
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .model import ARMS
from .runtime import ROOT,VARIANTS,source_digest,training_data_digest


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='highres-star-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['star','match','conv','control'])
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--phase',choices=('train','evaluate','all','report'),default='train')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--lr',type=float,default=5e-6)
    p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--audit-per-task',type=int,default=8)
    p.add_argument('--init-ckpt',type=Path)
    p.add_argument('--init-choice',choices=('best','last'),default='best')
    p.add_argument('--official',type=Path,default=ROOT/'ckpt/adair5d.ckpt')
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--tasks',nargs='+',choices=('enhance','denoise','derain','dehaze','deblur'),
                   default=['enhance','denoise','derain','dehaze','deblur'])
    p.add_argument('--gopro-samples',type=int,choices=(0,100),default=0)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    return p


def configuration(args,arm,code,data,official):
    cfg=dict(version=1,arm=arm,epochs=args.epochs,run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        official=str(args.official.resolve()),official_sha256=official,source_sha256=code,training_data_sha256=data,
        precision=args.precision,lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        report_directory=str(ROOT/'experiment_results/highres_star'/args.tag/arm),audit_per_task=args.audit_per_task,
        recipe='original_profile; 3072 samples; crop192; batch2/accumulate4; seed20261013; val0.1',
        loss='final_L1_only',schedule='constant peaks; no warmup/decay',
        activation_checkpointing='nonreentrant original TransformerBlocks and new encoder-B full stage; training only',
        initial_checkpoint=str(args.init_ckpt.resolve()),initial_sha256=args.initial_info['sha256'],
        initial_epoch=args.initial_info['epoch'],initial_run=args.initial_info['run_name'],
        carrier_source_sha256=args.initial_info['source_sha256'],
        backbone='all original encoder/latent/decoder plus trained cross-context; new encoder-B full stage and fusion projections use new_module_lr',
        target='encoder B gains HxW first stage; HxW fusion into A plus existing H/2,H/4 cross fusions',
        source='trained cross-scale carrier; preserve all frequency masks, GDFNs and existing context/fusion paths',
        operator='unmodified cross carrier' if arm=='control' else 'shared stem/head plus capacity-near ordinary conv core' if arm=='conv' else 'encoder-B full stage with StarModule and DFFN, replacing window matching' if arm=='star' else 'previous independent-descriptor window matching core',
        migration='zero fine-fusion and new down-projection; old RGB down path preserved; all arms initially exactly equal chosen carrier; fresh Adam for every arm',
        selection='five-family mean delta vs fixed official; denoise averaged first; no task gates or penalties',
        controls='star/conv/match/control share initial carrier, draws, all-scope LRs and budget; conv capacity matched to star; match is functional comparison',
        test_policy='test24/74 diagnostic only; no clean inference input or auxiliary teacher loss')
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def train_command(cfg,path,resume=None):
    command=common_command({**cfg,'arm':'conv'},path,resume)
    command[3]='experiments.highres_star.train'
    command[command.index('--model-variant')+1]=VARIANTS[cfg['arm']]
    command[command.index('--cart-backbone-scope')+1]='all'
    if resume is None:command[command.index('--init-backbone')+1]=cfg['initial_checkpoint']
    return command


def checkpoint_status(cfg,directory):
    directory=Path(directory)
    best=list(directory.glob('best-balanced-*.ckpt'))
    if len(best)>1:raise RuntimeError(f'Multiple bests: {directory}')
    last=directory/'last.ckpt'
    paths=([last] if last.exists() else [])+best
    if not paths:
        if list(directory.glob('*.ckpt')) or (directory/'training_complete.json').exists():
            raise RuntimeError('Unsupported partial checkpoint directory')
        return None,False
    candidates=[]
    for path in paths:
        cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        hp=cp['hyper_parameters'];epoch=cp['epoch']+1;step=epoch*384
        if hp.get('study_configuration')!=cfg or hp.get('highres_star_version')!=1:
            raise RuntimeError('Snapshot configuration/version changed')
        if not 1<=epoch<=cfg['epochs'] or cp['global_step']!=step or cp.get('context_spatial_optimizer_steps')!=dict(attempted=step,successful=step):
            raise RuntimeError('Only full finite-update epochs may resume')
        if len(cp.get('optimizer_states',[]))!=1 or len(cp.get('lr_schedulers',[]))!=1 or cp['lr_schedulers'][0]['last_epoch']!=step:
            raise RuntimeError('Optimizer/scheduler state is incomplete')
        optimizer=cp['optimizer_states'][0]
        expected=dict(frequency_shared=cfg['lr'])
        if cfg['arm']!='control':expected['new_modules']=cfg['new_module_lr']
        expected['main_backbone']=cfg['backbone_lr']
        if not optimizer.get('state') or [g.get('name') for g in optimizer['param_groups']]!=list(expected):
            raise RuntimeError('Optimizer moments or parameter group order missing')
        rates={g['name']:g['lr'] for g in optimizer['param_groups']}
        if rates!=expected:
            raise RuntimeError('Learning rates differ')
        fit=cp['loops']['fit_loop']
        for key,count in [('epoch_loop.batch_progress',1536),('epoch_loop.val_loop.batch_progress',570)]:
            progress=fit[key]
            if not progress['is_last_batch'] or any(progress['current'][part]!=count for part in ('ready','started','processed','completed')):
                raise RuntimeError('Epoch snapshot has incomplete train/validation batches')
        candidates.append((epoch,path==last,path,cp))
    epoch,_,path,cp=max(candidates,key=lambda row:row[:2])
    validate_best_bookkeeping(cp,directory)
    done=directory/'training_complete.json'
    if done.exists() and (epoch!=cfg['epochs'] or json.loads(done.read_text()).get('completed_epochs')!=epoch):
        raise RuntimeError('Completion marker disagrees with checkpoint')
    print(f'Resume {cfg["arm"]}: epoch{epoch}, step{cp["global_step"]}, {path.name}',flush=True)
    return path,epoch==cfg['epochs']


def evaluation_commands(args,cfg,output):
    previous=test_helpers.VARIANTS;test_helpers.VARIANTS=VARIANTS
    try:commands=test_helpers.evaluation_commands(args,cfg,output)
    finally:test_helpers.VARIANTS=previous
    for command in commands:command[3]='experiments.highres_star.evaluate'
    return commands


def report(output,arms):
    previous=test_helpers.VARIANTS;test_helpers.VARIANTS=VARIANTS
    try:test_helpers.write_report(output,arms)
    finally:test_helpers.VARIANTS=previous


def main():
    args=parser().parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag) or args.epochs<1 or args.audit_per_task<1:
        raise ValueError('Invalid tag/epochs/audit count')
    if len(set(args.arms))!=len(args.arms) or len(set(args.tasks))!=len(args.tasks):raise ValueError('Duplicate arms/tasks')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.backbone_lr,args.new_module_lr)):
        raise ValueError('Invalid learning rate')
    output=ROOT/'experiment_results/highres_star'/args.tag
    if args.phase=='report':
        if not args.dry_run:report(output,args.arms)
        return
    if args.preflight_only and args.phase not in ('train','all'):raise ValueError('Preflight applies to training only')
    if args.phase=='evaluate':
        for arm in args.arms:
            test_helpers.best_checkpoint(dict(arm=arm,run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013'))
    from experiments.highres_structure.initialization import resolve_initialization
    args.init_ckpt,args.initial_info=resolve_initialization(args.init_ckpt,args.init_choice)
    code,data,official=source_digest(),training_data_digest(),file_digest(args.official)
    if args.initial_info['training_data_sha256']!=data:raise RuntimeError('Carrier training data differs from the current reduced study')
    jobs=[configuration(args,arm,code,data,official) for arm in args.arms]
    # Check all signed recipes before starting the first arm.
    for cfg in jobs:
        path=Path(cfg['report_directory'])/'configuration.json'
        if path.exists() and json.loads(path.read_text())!=cfg:
            raise RuntimeError(f'Configuration changed: {path}; use a new tag')
    def execute():
        for cfg in jobs:
            path=Path(cfg['report_directory'])/'configuration.json'
            directory=ROOT/'experiment_checkpoints'/cfg['run_name']
            if args.phase in ('train','all'):
                resume,complete=checkpoint_status(cfg,directory)
                command=train_command(cfg,path,resume);print(shlex.join(command),flush=True)
                if not args.dry_run and not complete:
                    ensure_gpu_idle();atomic_json(path,cfg);subprocess.run(command,cwd=ROOT,check=True)
            if args.phase in ('evaluate','all'):
                if args.dry_run and not list(directory.glob('best-balanced-*.ckpt')):
                    print(f'EVAL after training: {cfg["arm"]}; save PNGs; full standard sets; '
                          f'GoPro={args.gopro_samples or "full"}',flush=True)
                else:
                    for command in evaluation_commands(args,cfg,output):
                        print(shlex.join(command),flush=True)
                        if not args.dry_run:ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)
            if not args.dry_run:report(output,args.arms)
    if args.dry_run:
        if args.preflight_only:print('Would check synthetic GPU batches only.')
        else:execute()
        print('Dry run only; no training, inference or writes.');return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase in ('train','all'):
            from .preflight import protocol,run as preflight
            path=output/'preflight.json';proof=json.loads(path.read_text()) if path.exists() else {}
            if not proof.get('passed') or proof.get('protocol')!=protocol(jobs[0]) or not set(args.arms).issubset({r['arm'] for r in proof.get('records',[])}):
                ensure_gpu_idle();preflight(jobs,path)
            if args.preflight_only:print('Preflight only; no formal training.');return
        execute()


if __name__=='__main__':main()
