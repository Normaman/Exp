"""Equal-budget visual-demand supervision study; never auto-launch on import."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

from experiments.cross_band_kernel import run as common
from experiments.lifting_recovery.run import default_source
from experiments.afr_fre.foreground import terminal_command
from utils.evaluation_progress import atomic_json,file_digest
from .operators import ARMS

ROOT=Path(__file__).resolve().parents[2]


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='local-visual-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    for name in ('init-ckpt','train-root','lists-root'):p.add_argument('--'+name,type=Path)
    for name,value in (('epochs',30),('samples-per-epoch',3072),('patch-size',192),
        ('batch-size',2),('accumulate-grad-batches',4),('num-workers',2),('seed',20261013)):
        p.add_argument('--'+name,type=int,default=value)
    for name,value in (('backbone-lr',5e-6),('retained-lr',1e-5),('new-module-lr',5e-5),
        ('demand-weight',.01),('demand-tau',.05)):
        p.add_argument('--'+name,type=float,default=value)
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true')
    return p


def recipe(args,arm):
    if arm not in args.arms or not args.arms or len(set(args.arms))!=len(args.arms):
        raise ValueError('Distinct selected arms required')
    if args.batch_size*args.accumulate_grad_batches!=8:
        raise ValueError('Effective batch8 fixed for comparable update budgets')
    if not all(math.isfinite(v) and v>0 for v in (args.demand_weight,args.demand_tau)):
        raise ValueError('Positive finite proxy weight/tau required')
    try:server=Path('/root/autodl-tmp/data_reduced/Train').is_dir()
    except PermissionError:server=False
    train=args.train_root or (Path('/root/autodl-tmp/data_reduced/Train') if server else ROOT/'data_reduced/Train')
    values=dict(vars(args),arm='full',init_ckpt=args.init_ckpt or default_source(),
        train_root=train,lists_root=args.lists_root or train.parent/'lists',fit_updates=0,fit_lr=2e-4,fit_eval_interval=128)
    cfg=common.recipe(SimpleNamespace(**values))
    dependencies=('experiments/cross_band_kernel/train.py','experiments/afr_fre/train.py',
        'experiments/fmr_fre_v2/structure_metrics.py','experiments/fmr_fre_v2/audit.py',
        'experiments/joint_band_recovery/model.py','experiments/joint_band_recovery/operators.py',
        'experiments/lifting_recovery/run.py')
    cfg.update(study='local_visual_guidance',arm=arm,
        demand_weight=args.demand_weight,demand_tau=args.demand_tau,
        initialization='exact AFEM source; all source tensors unchanged; demand=.5, redistribution identity; NO fitting',
        loss='final L1; supervised arm additionally proxy-map L1 on ALL five tasks',
        comparison='same architecture/capacity/seed/source/initial outputs/effective batch/updates; map supervision only',
        auxiliary_gradient_scope='new visual head only; descriptor stop-gradient AFTER pretrained norm',
        target='area(mean_RGB(abs(input-GT)))/(area_error+tau); NOT confidence or a clean/rain segmentation',
        no_task_label_condition=True,CLIP=False,intervention_crops_per_task=10,
        updates_per_epoch=cfg['samples_per_epoch']//8,total_updates=cfg['epochs']*cfg['samples_per_epoch']//8,
        code_sha256={**cfg['code_sha256'],**{n:file_digest(ROOT/n) for n in dependencies},
            **{str(p.relative_to(ROOT)):file_digest(p) for p in (ROOT/'experiments/local_visual_guidance').glob('*.py')}})
    return cfg


def directories(cfg):
    return (ROOT/'experiment_results/local_visual_guidance'/cfg['tag']/cfg['arm'],
            ROOT/'experiment_checkpoints'/(cfg['tag']+'-'+cfg['arm']))


def check_job(cfg,resume):
    results,weights=directories(cfg);path=results/'configuration.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise RuntimeError('Changed recipe; use a new tag')
    if not path.exists() and ((results.exists() and any(results.iterdir())) or (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError('Unrecognized existing files; refusing overwrite')
    if resume and (not path.exists() or not (weights/'last.ckpt').exists()):
        raise RuntimeError('No matching completed-epoch checkpoint')
    if not resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError('Existing weights; use exact-recipe resume')
    return path


def main():
    args=parser().parse_args();os.chdir(ROOT);jobs=[]
    for arm in args.arms:
        cfg=recipe(args,arm);path=check_job(cfg,args.resume)
        command=[sys.executable,'-u','-m','experiments.local_visual_guidance.train','--config',str(path)]
        if args.resume:command.append('--resume')
        jobs.append((cfg,path,command));print(shlex.join(command),flush=True)
    cfg=jobs[0][0]
    print(f"Selected {args.arms}; {cfg['epochs']} epochs EACH; NO CLIP, NO Fre replacement, NO fitting.\n"
        'Same AFEM source and exact initial outputs; only map supervision differs.\n'
        'All five task families; noise25 only; reduced train; grouped370 validation crops.\n'
        f"patch{cfg['patch_size']}, batch{cfg['batch_size']} x accumulate{cfg['accumulate']}; "
        f"{cfg['updates_per_epoch']} updates/epoch; {cfg['total_updates']} updates PER ARM.\n"
        f"All active backbone unfrozen; constant LRs {cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}.\n"
        'Full initial validation; every5 epochs trend/condition interventions; no automatic LR reduction/early stop.',flush=True)
    if args.dry_run:return
    if not sys.stdin.isatty() or not sys.stdout.isatty():raise RuntimeError('Run in a terminal, not nohup/pipe/redirection')
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/'.local_visual_guidance.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,command in jobs:
            check_gpu_idle();check_job(cfg,args.resume)
            if not path.exists():atomic_json(path,cfg)
            try:subprocess.run(terminal_command(command,path.parent/'console.log'),cwd=ROOT,check=True)
            except subprocess.CalledProcessError as error:raise SystemExit(error.returncode) from None


if __name__=='__main__':main()
