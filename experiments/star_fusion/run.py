"""Offline original/conv/Star cross-band interaction replacement study."""
import argparse
import csv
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
from .runtime import ROOT,VARIANTS,source_digest,training_data_digest
from .model import ARMS,TARGET


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='star-fusion-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['star','conv'])
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--replacement-updates',type=int,default=1536,help='Fixed bridge from old to new interaction; default4 epochs')
    p.add_argument('--phase',choices=('train','evaluate','all','report'),default='train')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--lr',type=float,default=5e-6)
    p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--audit-per-task',type=int,default=8)
    p.add_argument('--official',type=Path,default=ROOT/'ckpt/adair5d.ckpt')
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--tasks',nargs='+',choices=('enhance','denoise','derain','dehaze','deblur'),default=['enhance','denoise','derain','dehaze','deblur'])
    p.add_argument('--gopro-samples',type=int,choices=(0,100),default=0)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    return p


def configuration(args,arm,code,data,official):
    cfg=dict(version=1,arm=arm,epochs=args.epochs,run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        official=str(args.official.resolve()),official_sha256=official,source_sha256=code,training_data_sha256=data,
        precision=args.precision,lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        report_directory=str(ROOT/'experiment_results/star_fusion'/args.tag/arm),
        replacement_updates=args.replacement_updates,audit_per_task=args.audit_per_task,
        recipe='original_profile; 3072 samples; crop192; batch2/accumulate4; seed20261013; val0.1',
        loss='final_L1_only',schedule='constant peaks; replacement bridge changes architecture mix only, not LR',
        backbone='decoder_latent + original frequency modules; encoder frozen',target=TARGET,
        source='official AdaIR; original masks and cross attention; all GDFNs unchanged; no V module, experts, RGB branch or DFFN',
        operator='two-input StarModule low->frequency and high->spatial; multiplication+original channel modulation; shared original projection'
                 if arm=='star' else 'ordinary concat-bottleneck-depthwise7 mixing' if arm=='conv' else 'original FreRefine',
        replacement='new aggregation = .5*(low+high)+operator(low,high); old gates used only during fixed migration or explicit diagnostics',
        initialization='exact official output at alpha0; new aggregation is not claimed equivalent at alpha1',
        selection='five-family mean delta PSNR, no task gates/penalties; final best requires pure new architecture',
        migration='first replacement_updates successful updates blend old->new; old gates frozen in star/conv; shared proj remains trainable',
        controls='star/conv same location and bridge; near-active-parameter count; original arm has no bridge',
        test_policy='GT only for training reconstruction and diagnostics; test24/74 never used for training or selection')
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def train_command(cfg,path,resume=None):
    command=common_command({**cfg,'arm':'conv'},path,resume)
    command[3]='experiments.star_fusion.train';command[command.index('--model-variant')+1]=VARIANTS[cfg['arm']]
    return command


def checkpoint_status(cfg,directory):
    directory=Path(directory);last=directory/'last.ckpt';best=list(directory.glob('best-balanced-*.ckpt'))
    if len(best)>1:raise RuntimeError('Multiple balanced-best files')
    paths=([last] if last.is_file() else [])+best
    if not paths:
        if list(directory.glob('*.ckpt')) or (directory/'training_complete.json').exists():raise RuntimeError('Unsupported partial snapshots')
        return None,False
    candidates=[]
    for path in paths:
        cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True);hp=cp['hyper_parameters']
        epoch=cp['epoch']+1;step=epoch*384
        if hp.get('study_configuration')!=cfg or hp.get('star_fusion_version')!=1:raise RuntimeError('Configuration/version changed')
        if not 1<=epoch<=cfg['epochs'] or cp['global_step']!=step or cp.get('context_spatial_optimizer_steps')!=dict(attempted=step,successful=step):
            raise RuntimeError('Only complete finite-update epochs may resume')
        if len(cp.get('optimizer_states',[]))!=1 or len(cp.get('lr_schedulers',[]))!=1 or cp['lr_schedulers'][0]['last_epoch']!=step:
            raise RuntimeError('Optimizer/scheduler state incomplete')
        optimizer=cp['optimizer_states'][0]
        expected=dict(frequency_shared=cfg['lr'])
        if cfg['arm']!='original':expected['new_modules']=cfg['new_module_lr']
        expected['main_backbone']=cfg['backbone_lr']
        if not optimizer.get('state') or [g['name'] for g in optimizer['param_groups']]!=list(expected):raise RuntimeError('Optimizer moments/groups changed')
        if {g['name']:g['lr'] for g in optimizer['param_groups']}!=expected:raise RuntimeError('Learning rates changed')
        fit=cp['loops']['fit_loop']
        for key,count in [('epoch_loop.batch_progress',1536),('epoch_loop.val_loop.batch_progress',570)]:
            progress=fit[key]
            if not progress['is_last_batch'] or any(progress['current'][part]!=count for part in ('ready','started','processed','completed')):
                raise RuntimeError('Train/validation epoch is incomplete')
        pure=cfg['arm']=='original'
        if not pure:
            alpha=float(cp['state_dict']['net.'+TARGET+'.replacement_progress'])
            expected_alpha=min(1.,step/cfg['replacement_updates'])
            if abs(alpha-expected_alpha)>1e-6:raise RuntimeError('Replacement progress differs from optimizer counters')
            pure=alpha==1.
        if path in best and not pure:raise RuntimeError('A migration snapshot cannot be the final balanced best')
        candidates.append((epoch,path==last,path,cp,pure))
    epoch,_,path,cp,pure=max(candidates,key=lambda row:row[:2])
    if best:validate_best_bookkeeping(cp,directory)
    else:
        states=[s for s in cp.get('callbacks',{}).values() if s.get('monitor')=='val_score']
        if pure or len(states)!=1 or states[0].get('best_model_path'):raise RuntimeError('Missing eligible best snapshot')
    done=directory/'training_complete.json'
    if done.exists() and (epoch!=cfg['epochs'] or json.loads(done.read_text()).get('completed_epochs')!=epoch):
        raise RuntimeError('Completion marker disagrees with checkpoint')
    print(f'Resume {cfg["arm"]}: epoch{epoch}, step{cp["global_step"]}, pure={pure}, {path.name}',flush=True)
    return path,epoch==cfg['epochs']


def evaluation_commands(args,cfg,output):
    previous=test_helpers.VARIANTS;test_helpers.VARIANTS=VARIANTS
    try:commands=test_helpers.evaluation_commands(args,cfg,output)
    finally:test_helpers.VARIANTS=previous
    for command in commands:command[3]='experiments.star_fusion.evaluate'
    return commands


def report(output,arms):
    from evaluate_experiment import write_csv
    validation=[];tests=[]
    for arm in arms:
        rows=[json.loads(p.read_text()) for p in (output/arm).glob('validation-*.json')]
        eligible=[r for r in rows if r['eligible_for_selection']]
        if eligible:
            best=max(eligible,key=lambda r:r['score'])
            validation.append(dict(arm=arm,best_epoch=best['epoch'],score=best['score'],eligible_epochs=len(eligible),
                **{task:best['deltas'][task] for task in ('denoise','derain','dehaze','deblur','enhance')}))
        for path in (output/'evaluations'/VARIANTS[arm]).glob('*/summary_metrics.csv'):
            for row in csv.DictReader(path.open(newline='')):
                if row['dataset']!='macro_average':tests.append(dict(arm=arm,scope=path.parent.name,**row))
    if validation:write_csv(output/'validation_comparison.csv',validation,list(validation[0]))
    if tests:write_csv(output/'test_comparison.csv',tests,list(tests[0]))
    print(json.dumps(dict(validation=validation,test=tests),indent=2),flush=True)


def main():
    args=parser().parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag) or args.epochs<1 or args.audit_per_task<1:raise ValueError('Invalid tag/epochs/audits')
    if not 1<=args.replacement_updates<=args.epochs*384:raise ValueError('Replacement must finish within the training budget')
    if len(set(args.arms))!=len(args.arms) or len(set(args.tasks))!=len(args.tasks):raise ValueError('Duplicate arms/tasks')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.backbone_lr,args.new_module_lr)):raise ValueError('Invalid learning rate')
    if args.preflight_only and args.phase not in ('train','all'):raise ValueError('Preflight requires train/all')
    output=ROOT/'experiment_results/star_fusion'/args.tag
    if args.phase=='report':
        if not args.dry_run:report(output,args.arms)
        return
    if args.phase=='evaluate':
        for arm in args.arms:test_helpers.best_checkpoint(dict(arm=arm,run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013'))
    code,data,official=source_digest(),training_data_digest(),file_digest(args.official)
    jobs=[configuration(args,arm,code,data,official) for arm in args.arms]
    for cfg in jobs:
        path=Path(cfg['report_directory'])/'configuration.json'
        if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError(f'Configuration changed: {path}; use another tag')
    def execute():
        for cfg in jobs:
            path=Path(cfg['report_directory'])/'configuration.json';directory=ROOT/'experiment_checkpoints'/cfg['run_name']
            if args.phase in ('train','all'):
                resume,complete=checkpoint_status(cfg,directory);command=train_command(cfg,path,resume)
                print(shlex.join(command),flush=True)
                if not args.dry_run and not complete:
                    ensure_gpu_idle();atomic_json(path,cfg);subprocess.run(command,cwd=ROOT,check=True)
            if args.phase in ('evaluate','all'):
                if args.dry_run and not list(directory.glob('best-balanced-*.ckpt')):
                    print(f'EVAL after pure-stage training: {cfg["arm"]}; PNGs; full standard sets; GoPro={args.gopro_samples or "full"}',flush=True)
                else:
                    for command in evaluation_commands(args,cfg,output):
                        print(shlex.join(command),flush=True)
                        if not args.dry_run:ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)
            if not args.dry_run:report(output,args.arms)
    if args.dry_run:
        if args.preflight_only:print('Would check synthetic migration/native GPU batches only.')
        else:execute()
        print('Dry run only; no writes, training or inference.');return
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
