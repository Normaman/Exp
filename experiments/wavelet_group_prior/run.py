"""Three-way coefficient-prior comparison; no original continuation arm."""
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

from experiments.afr_fre.foreground import terminal_command
from experiments.cross_band_kernel import run as common
from experiments.lifting_recovery.run import default_source
from utils.evaluation_progress import atomic_json, file_digest
from .operators import ARMS, DEPTH

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', default='wavelet-group-prior-v1')
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    for key in ('init-ckpt', 'train-root', 'lists-root'):
        p.add_argument('--'+key, type=Path)
    for key,value in (('epochs',30), ('samples-per-epoch',3072), ('patch-size',192),
            ('batch-size',2), ('accumulate-grad-batches',4), ('num-workers',2),
            ('seed',20261013), ('fit-updates',512), ('fit-eval-interval',128)):
        p.add_argument('--'+key, type=int, default=value)
    for key,value in (('backbone-lr',5e-6), ('retained-lr',1e-5), ('new-module-lr',5e-5), ('fit-lr',2e-4)):
        p.add_argument('--'+key, type=float, default=value)
    p.add_argument('--carrier-adapter-lr',type=float,default=5e-5)
    p.add_argument('--precision', choices=('bf16-mixed','32-true'), default='bf16-mixed')
    for key in ('resume', 'dry-run', 'prepare-only'):
        p.add_argument('--'+key, action='store_true')
    return p


def recipe(args, arm):
    if not math.isfinite(args.carrier_adapter_lr) or args.carrier_adapter_lr<=0:
        raise ValueError('Positive finite carrier adapter LR required')
    if not args.arms or len(set(args.arms))!=len(args.arms) or arm not in args.arms:
        raise ValueError('Distinct selected arms required')
    if args.batch_size*args.accumulate_grad_batches != 8:
        raise ValueError('Effective batch8 fixed; preserve384 updates at3072 draws')
    try:
        server = Path('/root/autodl-tmp/data_reduced/Train').is_dir()
    except PermissionError:
        server = False
    train = args.train_root or (Path('/root/autodl-tmp/data_reduced/Train') if server else ROOT/'data_reduced/Train')
    values = dict(vars(args), arm='full', init_ckpt=args.init_ckpt or default_source(),
        train_root=train, lists_root=args.lists_root or train.parent/'lists')
    cfg = common.recipe(SimpleNamespace(**values))
    deps = ('experiments/lifting_recovery/run.py', 'experiments/cross_band_kernel/train.py',
        'experiments/afr_fre/train.py', 'experiments/band_channel_recovery/prepare.py',
        'experiments/joint_band_recovery/model.py', 'experiments/joint_band_recovery/operators.py',
        'experiments/fmr_fre_v2/structure_metrics.py', 'experiments/fmr_fre_v2/audit.py',
        'experiments/deformable_band_reparam/train.py',
        'experiments/local_band_transfer_v2/operators.py',
        'scripts/run_wavelet_group_prior.sh', 'scripts/run_wavelet_group_prior_server.sh',
        'scripts/evaluate_wavelet_group_prior.sh', 'scripts/run_wavelet_group_prior_pair20_server.sh',
        'experiments/wavelet_proximal/operators.py')
    cfg.update(study='wavelet_group_prior', arm=arm, depth=DEPTH,
        initialization='one common priors-OFF fit; exact shared float tensors; arm priors enabled after fit',
        comparison='pointwise vs nonlinear prior vs nonlinear+group support; nonlinear/group same trainable shapes, NOT FLOPs',
        carrier_adapter_lr=args.carrier_adapter_lr, group_offsets=[-4,-1,0,1,4],
        group_metric='structure + level + 0.25 relative-scale distance; fixed, detached',
        updates_per_epoch=cfg['samples_per_epoch']//8,
        total_updates=cfg['epochs']*cfg['samples_per_epoch']//8,
        loss='final L1 only', intervention_crops_per_task=10,
        old_fft=False, old_guide_ca=False, old_fre_refine=False, old_tail_ca=False,
        code_sha256={**cfg['code_sha256'], **{n:file_digest(ROOT/n) for n in deps},
            **{str(p.relative_to(ROOT)):file_digest(p) for p in (ROOT/'experiments/wavelet_group_prior').glob('*.py')}})
    return cfg


def directories(cfg):
    return ROOT/'experiment_results/wavelet_group_prior'/cfg['tag']/cfg['arm'], ROOT/'experiment_checkpoints'/(cfg['tag']+'-'+cfg['arm'])


def check_job(cfg, resume):
    results, weights = directories(cfg)
    path = results/'configuration.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError('Changed recipe; choose a NEW tag')
    if not path.exists() and ((results.exists() and any(results.iterdir())) or (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError('Unrecognized existing files; refusing overwrite')
    if resume and (not path.exists() or not (weights/'last.ckpt').exists()):
        raise RuntimeError('No completed-epoch native resume')
    if not resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError('Existing trained weights; use --resume')
    return path


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    if args.resume and args.prepare_only:
        raise ValueError('Resume never reruns preparation')
    jobs = []
    for arm in args.arms:
        cfg = recipe(args, arm)
        path = check_job(cfg, args.resume)
        command = [sys.executable,'-u','-m','experiments.wavelet_group_prior.train','--config',str(path)]
        if args.resume:
            command.append('--resume')
        if args.prepare_only:
            command.append('--prepare-only')
        jobs.append((cfg,path,command))
        print(shlex.join(command), flush=True)
    cfg = jobs[0][0]
    print(f"{args.arms}: {cfg['epochs']} NEW epochs EACH; {len(jobs)*cfg['epochs']} total arm-epochs.\n"
        'Three COMPLETE Fre replacements; AFEM/Star/TKSA carrier unchanged outside Fre.\n'
        'Tied dictionary + two updates; pointwise / ordinary nonlinear / nonlinear group-support priors.\n'
        f"ONE shared priors-OFF fit <= {cfg['fit_updates']} updates; fresh formal AdamW per arm.\n"
        f"Reduced data; five equal families; noise25; patch{cfg['patch_size']}; batch{cfg['batch_size']} x accumulate{cfg['accumulate']}.\n"
        f"{cfg['updates_per_epoch']} updates/epoch; constant LR backbone={cfg['backbone_lr']:g}, "
        f"Fre gains={cfg['retained_lr']:g}, AFEM/Star adapters={cfg['carrier_adapter_lr']:g}, new={cfg['new_lr']:g}; L1 only.\n"
        'Full initial validation reports migration damage; nonlinear/group same trainable tensors; pointwise smaller effective capacity; FLOPs/initial functions differ.\n'
        'Best+last; five-epoch reports; no automatic LR decay/early stop; original continuation NOT repeated.', flush=True)
    if args.dry_run:
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError('Run directly in terminal; no nohup/pipes')
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/'.wavelet_group_prior.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,command in jobs:
            check_gpu_idle()
            check_job(cfg, args.resume)
            if not path.exists():
                atomic_json(path, cfg)
            try:
                subprocess.run(terminal_command(command, path.parent/'console.log'), cwd=ROOT, check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None


if __name__ == '__main__':
    main()
