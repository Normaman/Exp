"""Paired three-scale FreRefine replacement; user-started foreground training."""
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
from utils.evaluation_progress import atomic_json, file_digest
from .operators import ARMS

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', default='overlap-guided-v1')
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    for n in ('init-ckpt', 'train-root', 'lists-root'):
        p.add_argument('--' + n, type=Path)
    for n, v in (('epochs', 30), ('samples-per-epoch', 3072), ('patch-size', 192), ('batch-size', 2),
                 ('accumulate-grad-batches', 4), ('num-workers', 2), ('seed', 20261013),
                 ('fit-updates', 512), ('fit-eval-interval', 128)):
        p.add_argument('--' + n, type=int, default=v)
    for n, v in (('backbone-lr', 5e-6), ('retained-lr', 1e-5), ('new-module-lr', 5e-5), ('fit-lr', 2e-4)):
        p.add_argument('--' + n, type=float, default=v)
    p.add_argument('--precision', choices=('bf16-mixed', '32-true'), default='bf16-mixed')
    for n in ('resume', 'dry-run', 'prepare-only'):
        p.add_argument('--' + n, action='store_true')
    return p


def recipe(args, arm):
    if not args.arms or len(set(args.arms)) != len(args.arms) or arm not in args.arms:
        raise ValueError('Distinct selected arms required')
    if args.batch_size * args.accumulate_grad_batches != 8:
        raise ValueError('Effective batch8 fixed; preserve 384 updates/epoch at3072 draws')
    try:
        server = Path('/root/autodl-tmp/data_reduced/Train').is_dir()
    except PermissionError:
        server = False
    train = args.train_root or (Path('/root/autodl-tmp/data_reduced/Train') if server else ROOT / 'data_reduced/Train')
    values = dict(vars(args), arm='full', init_ckpt=args.init_ckpt or default_source(), train_root=train,
                  lists_root=args.lists_root or train.parent / 'lists')
    cfg = common.recipe(SimpleNamespace(**values))
    dependencies = ('experiments/lifting_recovery/run.py', 'experiments/joint_band_recovery/model.py',
        'experiments/joint_band_recovery/operators.py', 'experiments/afr_fre/train.py',
        'experiments/cross_band_kernel/train.py', 'experiments/band_channel_recovery/prepare.py',
        'experiments/band_channel_recovery/model.py', 'experiments/band_channel_recovery/operators.py',
        'experiments/band_channel_recovery/__init__.py',
        'experiments/fmr_fre_v2/structure_metrics.py', 'experiments/fmr_fre_v2/audit.py')
    cfg.update(study='overlap_guided_fre', arm=arm,
        initialization='one shared spatial-core fit with frozen zero condition projections; exact paired initial function, NOT source equivalence',
        comparison='same stored parameters/source/prepared function/draws/updates; not equal effective capacity or trainable count',
        updates_per_epoch=cfg['samples_per_epoch'] // 8,
        total_updates=cfg['epochs'] * cfg['samples_per_epoch'] // 8,
        intervention_crops_per_task=10, loss='final L1 only', decoder_replaced=False,
        window_size=8, overlapping_kv_size=12, attention_chunk=64,
        code_sha256={**cfg['code_sha256'], **{n: file_digest(ROOT / n) for n in dependencies},
            **{str(p.relative_to(ROOT)): file_digest(p) for p in (ROOT / 'experiments/overlap_guided_fre').glob('*.py')}})
    return cfg


def directories(cfg):
    return (ROOT / 'experiment_results/overlap_guided_fre' / cfg['tag'] / cfg['arm'],
            ROOT / 'experiment_checkpoints' / (cfg['tag'] + '-' + cfg['arm']))


def check_job(cfg, resume):
    results, weights = directories(cfg)
    path = results / 'configuration.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError('Changed recipe; choose a NEW tag')
    if not path.exists() and ((results.exists() and any(results.iterdir())) or
                              (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError('Unrecognized existing files; refusing overwrite')
    if resume and (not path.exists() or not (weights / 'last.ckpt').exists()):
        raise RuntimeError('No native completed-epoch resume')
    if not resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError('Existing weights; exact recipe --resume only')
    return path


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    if args.resume and args.prepare_only:
        raise ValueError('Resume does not prepare again')
    jobs = []
    for arm in args.arms:
        cfg = recipe(args, arm)
        path = check_job(cfg, args.resume)
        command = [sys.executable, '-u', '-m', 'experiments.overlap_guided_fre.train', '--config', str(path)]
        if args.resume:
            command.append('--resume')
        if args.prepare_only:
            command.append('--prepare-only')
        jobs.append((cfg, path, command))
        print(shlex.join(command), flush=True)
    cfg = jobs[0][0]
    print(f"{args.arms}; {cfg['epochs']} epochs EACH ({len(jobs) * cfg['epochs']} arm-epochs).\n"
        'Replace ALL THREE FreRefine cores, NOT whole Fre or backbone. No original continuation arm.\n'
        'Keep soft FFT/front guide CA/tail CA/output scales; bottleneck RFEM+AFEM and decoder/TKSA unchanged.\n'
        'Spatial: Q/K/V from S; guided: Q(S), K/V(S)+Delta(L,H). OCA query8 / neighborhood12.\n'
        f"ONE common bounded fit <= {cfg['fit_updates']} updates, zero condition projections FROZEN; same paired initial outputs.\n"
        f"Reduced data, equal five families, sigma25 only; patch{cfg['patch_size']}; "
        f"batch{cfg['batch_size']} x accumulate{cfg['accumulate']}; {cfg['updates_per_epoch']} updates/epoch.\n"
        f"Constant LR {cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}; all ACTIVE backbone unfrozen; L1 only.\n"
        'Spatial arm freezes unused guide tensors; stored size equal, active capacity NOT identical.\n'
        'Full pre-update FP32 validation; five-epoch reports/interventions; compact best+last; no automatic stop/LR decay.', flush=True)
    if args.dry_run:
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError('Run directly in terminal; no nohup/pipes')
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT / '.overlap_guided_fre.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cfg, path, command in jobs:
            check_gpu_idle()
            check_job(cfg, args.resume)
            if not path.exists():
                atomic_json(path, cfg)
            try:
                subprocess.run(terminal_command(command, path.parent / 'console.log'), cwd=ROOT, check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None


if __name__ == '__main__':
    main()
