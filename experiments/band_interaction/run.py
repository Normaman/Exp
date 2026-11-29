"""Offline band-separated intra/inter attention on the trained dual carrier."""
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
from experiments.multiscale_tksa import run as parent
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.value_source_resume import validate_best_bookkeeping
from utils.evaluation_progress import atomic_json,protocol_digest
from .runtime import ROOT,VARIANTS,source_digest


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'experiment_checkpoints/dual-fre123-s25-v1-dual-40-seed20261013/last.ckpt')
    p.add_argument('--tag',default='band-interaction-dual-v1')
    p.add_argument('--arms',nargs='+',choices=tuple(VARIANTS),default=['control','intra','inter'])
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--migration-updates',type=int,default=3072)
    p.add_argument('--five-task-profile',choices=('uniform_five','preserve_family'),default='uniform_five')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--lr',type=float,default=5e-6);p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--audit-per-task',type=int,default=2)
    p.add_argument('--phase',choices=('train','evaluate','report'),default='train')
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--tasks',nargs='+',choices=('enhance','denoise','derain','dehaze','deblur'),default=['enhance','denoise','derain','dehaze','deblur'])
    p.add_argument('--gopro-samples',type=int,choices=(0,100),default=0)
    p.add_argument('--dry-run',action='store_true');p.add_argument('--preflight-only',action='store_true')
    return p


def inspect_carrier(path):
    from experiments.spatial_frequency.runtime import source_digest as carrier_digest
    cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    hp=cp['hyper_parameters'];cfg=hp.get('study_configuration',{})
    epoch=cp['epoch']+1;step=epoch*384
    if (hp.get('spatial_frequency_version')!=1 or cfg.get('arm')!='dual'
            or cfg.get('source_sha256')!=carrier_digest()
            or cfg.get('training_data_sha256')!=parent.training_data_digest()):
        raise RuntimeError('Need the complete trained dual-fusion carrier with matching source/data')
    if (cp.get('global_step')!=step or cp.get('context_spatial_optimizer_steps')!=dict(attempted=step,successful=step)
            or float(cp['state_dict']['net._fusion_progress'])!=1.):
        raise RuntimeError('Carrier must be a completed finite-update epoch with full dual fusion')
    from utils.evaluation_progress import file_digest
    official=Path(hp['reference_backbone']).resolve()
    if file_digest(official)!=cfg['official_sha256']:raise RuntimeError('Official reference changed')
    return dict(source_epoch=cfg['source_epoch']+epoch,source_completed_epochs=epoch,
        official_checkpoint=str(official),official_sha256=cfg['official_sha256'])


def configuration(args,arm):
    common=argparse.Namespace(**{**vars(args),'arm':'single','sparse_updates':args.migration_updates})
    previous=parent.inspect_source
    try:
        parent.inspect_source=inspect_carrier
        cfg=parent.configuration(common)
    finally:parent.inspect_source=previous
    cfg.pop('sparse_updates');cfg.pop('study_fingerprint')
    cfg.update(arm=arm,source_sha256=source_digest(),run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        report_directory=str(ROOT/'experiment_results/band_interaction'/args.tag/arm),
        band_interaction_version=1,migration_updates=args.migration_updates,audit_per_task=args.audit_per_task,
        architecture=dict(control='trained dual carrier unchanged',
            intra='two band-isolated window attention layers replace FreRefine gates',
            inter='band-isolated attention then cross-band-only attention replace FreRefine gates')[arm],
        targets='fre1/fre2/fre3 legacy.frequency_refine; all trained outer dual fusion preserved',
        preserved='three soft masks, single trained TKSA, trained six outer spatial cross-attentions and fusion projections',
        migration='frozen old FreRefine to new attention refinement; final old gates inactive; outer fusion always at phase1',
        window=8,shift=4,qk_dim='channels/4 rounded to heads',
        initialization='attention residual outputs zero; final projection copied; neutral half-sum is not functional equivalence at pure phase1',
        selection='equal five-family mean delta vs official; fully migrated snapshots only; no task gates',
        controls='intra and inter have identical parameter counts, operations and initialization; only second-layer band mask differs',
        ldt_relation='intra/inter spatial band masks adapted to recovery features, not Dformer, DA-SA, DC-only split, MoCo or full LDT',
        validation='same 370 fixed conditions; fully migrated intervention every5 epochs; test data never used for selection')
    cfg['study_fingerprint']=protocol_digest(cfg);return cfg


def command(cfg,path,resume=None):
    argv=parent.command({**cfg,'arm':'single'},path,resume)
    argv[3]='experiments.band_interaction.train'
    argv[argv.index('--model-variant')+1]=VARIANTS[cfg['arm']]
    return argv


def checkpoint_status(cfg,directory):
    directory=Path(directory);last=directory/'last.ckpt';bests=list(directory.glob('best-balanced-*.ckpt'))
    if len(bests)>1:raise RuntimeError('Multiple balanced best snapshots')
    paths=([last] if last.is_file() else [])+bests
    if not paths:
        if list(directory.glob('*.ckpt')) or (directory/'training_complete.json').exists():raise RuntimeError('Unsupported partial snapshots')
        return None,False
    rows=[]
    for path in paths:
        cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True);hp=cp['hyper_parameters']
        epoch=cp['epoch']+1;step=epoch*384
        if hp.get('band_interaction_version')!=1 or hp.get('study_configuration')!=cfg:raise RuntimeError('Resume configuration changed')
        if not 1<=epoch<=cfg['epochs'] or cp['global_step']!=step or cp.get('context_spatial_optimizer_steps')!=dict(attempted=step,successful=step):
            raise RuntimeError('Only complete finite-update epochs may resume')
        progress=1. if cfg['arm']=='control' else min(1.,step/cfg['migration_updates'])
        if abs(float(cp['state_dict']['net._band_progress'])-progress)>1e-6:raise RuntimeError('Fusion progress disagrees with counters')
        if path in bests and progress!=1.:raise RuntimeError('Best cannot be a migration mixture')
        if len(cp.get('optimizer_states',[]))!=1 or len(cp.get('lr_schedulers',[]))!=1:raise RuntimeError('Missing optimizer/scheduler')
        opt=cp['optimizer_states'][0];rates=dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
        if (not opt.get('state') or [g['name'] for g in opt['param_groups']]!=list(rates)
                or {g['name']:g['lr'] for g in opt['param_groups']}!=rates or cp['lr_schedulers'][0]['last_epoch']!=step):
            raise RuntimeError('Optimizer/scheduler changed')
        for key,count in [('epoch_loop.batch_progress',1536),('epoch_loop.val_loop.batch_progress',cfg['validation_cases'])]:
            p=cp['loops']['fit_loop'][key]
            if not p['is_last_batch'] or any(p['current'][k]!=count for k in ('ready','started','processed','completed')):raise RuntimeError('Incomplete epoch loop')
        rows.append((epoch,path==last,path,cp,progress))
    epoch,_,path,cp,progress=max(rows,key=lambda r:r[:2])
    if bests:validate_best_bookkeeping(cp,directory)
    else:
        states=[v for v in cp.get('callbacks',{}).values() if v.get('monitor')=='val_score']
        if progress==1. or len(states)!=1 or states[0].get('best_model_path'):raise RuntimeError('Missing eligible best snapshot')
    done=directory/'training_complete.json'
    if done.exists() and (epoch!=cfg['epochs'] or json.loads(done.read_text())['completed_epochs']!=epoch):raise RuntimeError('Completion marker disagrees')
    print(f'Resume {cfg["arm"]}: epoch{epoch}, step{epoch*384}, {path.name}',flush=True)
    return path,epoch==cfg['epochs']


def evaluation_commands(args,cfg,output):
    commands=parent.evaluation_commands(args,cfg,output)
    for argv in commands:argv[3]='experiments.band_interaction.evaluate'
    return commands


def report(output,arms):
    rows=[]
    for arm in arms:
        records=[json.loads(p.read_text()) for p in (output/arm).glob('validation-*.json')]
        eligible=[r for r in records if r['eligible']]
        if not eligible:continue
        best=max(eligible,key=lambda r:r['score'])
        rows.append(dict(arm=arm,epoch=best['epoch'],score=best['score'],**{t:best['metrics'][t]['psnr'] for t in best['metrics']}))
    if rows:
        with (output/'validation_comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(rows,indent=2),flush=True)


def main():
    args=parser().parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs<1 or not 1<=args.migration_updates<=args.epochs*384:
        raise ValueError('Invalid tag/budget')
    if len(set(args.arms))!=len(args.arms) or args.audit_per_task<1:raise ValueError('Invalid arms/audit count')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.backbone_lr,args.new_module_lr)):raise ValueError('Invalid LR')
    if args.preflight_only and args.phase!='train':raise ValueError('Preflight applies only to training')
    output=ROOT/'experiment_results/band_interaction'/args.tag
    if args.phase=='report':
        if not args.dry_run:report(output,args.arms)
        return
    if args.phase=='evaluate':
        for arm in args.arms:parent.test_helpers.best_checkpoint(dict(arm=arm,run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013'))
    jobs=[configuration(args,arm) for arm in args.arms]
    for cfg in jobs:
        path=Path(cfg['report_directory'])/'configuration.json'
        if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Signed recipe changed; use a new tag')
    def execute():
        for cfg in jobs:
            path=Path(cfg['report_directory'])/'configuration.json';directory=ROOT/'experiment_checkpoints'/cfg['run_name']
            if args.phase=='evaluate':
                if not path.exists():raise RuntimeError('Missing training configuration')
                for argv in evaluation_commands(args,cfg,output):
                    print(shlex.join(argv),flush=True)
                    if not args.dry_run:ensure_gpu_idle();subprocess.run(argv,cwd=ROOT,check=True)
                continue
            resume,complete=checkpoint_status(cfg,directory);argv=command(cfg,path,resume)
            print(shlex.join(argv),flush=True)
            if args.dry_run or complete:continue
            ensure_gpu_idle()
            from .preflight import run as preflight
            proof_path=output/(cfg['arm']+'-preflight.json')
            proof=json.loads(proof_path.read_text()) if proof_path.exists() else {}
            if not proof.get('passed') or proof.get('study_fingerprint')!=cfg['study_fingerprint']:preflight(cfg,proof_path)
            if not args.preflight_only:
                atomic_json(path,cfg);subprocess.run(argv,cwd=ROOT,check=True);report(output,args.arms)
    if args.dry_run:execute();print('Dry run only; no files or training.');return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute()


if __name__=='__main__':main()
