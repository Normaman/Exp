"""Three full-Fre replacements; separate channel collaboration and channel grouping."""
import argparse
import fcntl
import json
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
from .operators import ARMS,DEFAULT_ARMS

ROOT=Path(__file__).resolve().parents[2]


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='channel-kernel-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(DEFAULT_ARMS))
    for n in ('init-ckpt','train-root','lists-root'):p.add_argument('--'+n,type=Path)
    for n,v in (('epochs',30),('samples-per-epoch',3072),('patch-size',192),('batch-size',2),
        ('accumulate-grad-batches',4),('num-workers',2),('seed',20261013),('fit-updates',512),('fit-eval-interval',128)):
        p.add_argument('--'+n,type=int,default=v)
    for n,v in (('backbone-lr',5e-6),('retained-lr',1e-5),('new-module-lr',5e-5),('fit-lr',2e-4)):
        p.add_argument('--'+n,type=float,default=v)
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    for n in ('resume','dry-run','prepare-only'):p.add_argument('--'+n,action='store_true')
    return p


def recipe(args,arm):
    if not args.arms or len(set(args.arms))!=len(args.arms) or arm not in args.arms:
        raise ValueError('Distinct selected arms required')
    if args.batch_size*args.accumulate_grad_batches!=8:raise ValueError('Effective batch8 fixed; do not reduce optimizer-update budget')
    try:server=Path('/root/autodl-tmp/data_reduced/Train').is_dir()
    except PermissionError:server=False
    train=args.train_root or (Path('/root/autodl-tmp/data_reduced/Train') if server else ROOT/'data_reduced/Train')
    values=dict(vars(args),arm='full',init_ckpt=args.init_ckpt or default_source(),train_root=train,
        lists_root=args.lists_root or train.parent/'lists')
    cfg=common.recipe(SimpleNamespace(**values))
    dependencies=('experiments/afr_fre/train.py','experiments/cross_band_kernel/train.py',
        'experiments/lifting_recovery/run.py','experiments/joint_band_recovery/model.py',
        'experiments/joint_band_recovery/operators.py','experiments/band_channel_recovery/prepare.py',
        'experiments/band_channel_recovery/model.py','experiments/band_channel_recovery/operators.py',
        'experiments/band_channel_recovery/__init__.py',
        'experiments/fmr_fre_v2/structure_metrics.py','experiments/fmr_fre_v2/audit.py')
    cfg.update(study='channel_kernel_fre',arm=arm,initialization='local own bounded fit; channel/grouped same tied-kernel neutral-gain fit',
        comparison='local->channel changes channel mixer and capacity; channel->grouped same capacity and fitted function; all same source/draws/updates/context',
        updates_per_epoch=cfg['samples_per_epoch']//8,total_updates=cfg['epochs']*cfg['samples_per_epoch']//8,
        intervention_crops_per_task=10,loss='final L1 only',decoder_replaced=False,
        code_sha256={**cfg['code_sha256'],**{n:file_digest(ROOT/n) for n in dependencies},
            **{str(p.relative_to(ROOT)):file_digest(p) for p in (ROOT/'experiments/channel_kernel_fre').glob('*.py')}})
    return cfg


def directories(cfg):
    return ROOT/'experiment_results/channel_kernel_fre'/cfg['tag']/cfg['arm'],ROOT/'experiment_checkpoints'/(cfg['tag']+'-'+cfg['arm'])


def check_job(cfg,resume):
    results,weights=directories(cfg);path=results/'configuration.json'
    if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Changed recipe; choose a NEW tag')
    if not path.exists() and ((results.exists() and any(results.iterdir())) or (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError('Unrecognized existing files; refusing overwrite')
    if resume and (not path.exists() or not (weights/'last.ckpt').exists()):raise RuntimeError('No native completed-epoch resume')
    if not resume and weights.exists() and any(weights.iterdir()):raise RuntimeError('Existing weights; exact recipe --resume only')
    return path


def main():
    args=parser().parse_args();os.chdir(ROOT);jobs=[]
    if args.resume and args.prepare_only:raise ValueError('Resume does not prepare again')
    for arm in args.arms:
        cfg=recipe(args,arm);path=check_job(cfg,args.resume)
        command=[sys.executable,'-u','-m','experiments.channel_kernel_fre.train','--config',str(path)]
        if args.resume:command.append('--resume')
        if args.prepare_only:command.append('--prepare-only')
        jobs.append((cfg,path,command));print(shlex.join(command),flush=True)
    cfg=jobs[0][0]
    print(f"{args.arms}; {cfg['epochs']} epochs EACH. Three COMPLETE Fre replacements; decoder untouched.\n"
        f"Bounded fitting <= {cfg['fit_updates']} updates per FAMILY (local / channel), then fresh optimizers.\n"
        'No old RGB FFT guide / FreRefine. Reuse tail projections with NEW Q/K(S), local-kernel V ordering.\n'
        f"Five equal task families, noise25 only, reduced data; patch{cfg['patch_size']}; batch{cfg['batch_size']} x accumulate{cfg['accumulate']}.\n"
        f"{cfg['updates_per_epoch']} updates/epoch; {cfg['total_updates']} per arm. All active backbone unfrozen.\n"
        f"Constant LR {cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}; L1 only.\n"
        'Bottleneck RFEM+AFEM retained; full pre-update validation reports migration damage; no full-recovery gate.\n'
        'Every5 epochs trends/interventions; best+last only; no automatic decay or early stop.',flush=True)
    if args.dry_run:return
    if not sys.stdin.isatty() or not sys.stdout.isatty():raise RuntimeError('Run directly in terminal; no nohup/pipes')
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/'.channel_kernel_fre.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,command in jobs:
            check_gpu_idle();check_job(cfg,args.resume)
            if not path.exists():atomic_json(path,cfg)
            try:subprocess.run(terminal_command(command,path.parent/'console.log'),cwd=ROOT,check=True)
            except subprocess.CalledProcessError as error:raise SystemExit(error.returncode) from None


if __name__=='__main__':main()
