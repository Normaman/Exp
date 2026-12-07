"""Paired neighbor-gradient reparameterization: two10-epoch pilots; no fitting/auto start."""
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
    p.add_argument('--tag', default='deformable-reparam-v1')
    p.add_argument('--arms', nargs='+', choices=ARMS, default=['decoupled'])
    for name in ('init-ckpt', 'train-root', 'lists-root'):
        p.add_argument('--' + name, type=Path)
    for name, value in (('epochs', 10), ('samples-per-epoch', 3072), ('patch-size', 192), ('batch-size', 2),
                       ('accumulate-grad-batches', 4), ('num-workers', 2), ('seed', 20261013)):
        p.add_argument('--' + name, type=int, default=value)
    for name, value in (('backbone-lr', 5e-6), ('retained-lr', 1e-5), ('new-module-lr', 5e-5)):
        p.add_argument('--' + name, type=float, default=value)
    p.add_argument('--precision', choices=('bf16-mixed', '32-true'), default='bf16-mixed')
    for name in ('resume', 'dry-run', 'audit-only'):
        p.add_argument('--' + name, action='store_true')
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
                  lists_root=args.lists_root or train.parent / 'lists', fit_updates=0, fit_eval_interval=1, fit_lr=2e-4)
    cfg = common.recipe(SimpleNamespace(**values))
    for key in ('fit_updates', 'fit_eval_interval', 'fit_lr'):
        cfg.pop(key)
    dependencies = ('experiments/deformable_band_fre/operators.py', 'experiments/lifting_recovery/run.py', 'experiments/joint_band_recovery/model.py',
        'experiments/joint_band_recovery/operators.py', 'experiments/afr_fre/train.py',
        'experiments/cross_band_kernel/train.py', 'experiments/fmr_fre_v2/structure_metrics.py',
        'experiments/fmr_fre_v2/audit.py')
    cfg.update(study='deformable_band_reparam', arm=arm,
        initialization='all source tensors unchanged; zero coefficient deltas/offsets; NO functional fitting',
        comparison='same source/function/parameters/active count/fields/draws/updates; only fixed-coordinate reference mass 0 vs 1',
        neighbor_reference_mass=float(arm=='decoupled'), coefficients='signed tanh; not probabilities',
        offset_reference='uniform valid noncenter anchors; no value detach; no moving reference',
        updates_per_epoch=cfg['samples_per_epoch'] // 8,
        total_updates=cfg['epochs'] * cfg['samples_per_epoch'] // 8,
        intervention_crops_per_task=10, loss='final L1 only', decoder_replaced=False,
        groups=4, samples_per_band=9, max_offset_feature_pixels=4., row_chunk=8, initial_atol=1e-6,
        code_sha256={**cfg['code_sha256'], **{n: file_digest(ROOT / n) for n in dependencies},
            **{str(p.relative_to(ROOT)): file_digest(p) for p in (ROOT / 'experiments/deformable_band_reparam').glob('*.py')}})
    return cfg


def directories(cfg):
    return (ROOT / 'experiment_results/deformable_band_reparam' / cfg['tag'] / cfg['arm'],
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
    if args.resume and args.audit_only:
        raise ValueError('Audit-only checks initialization, not a resumed model')
    jobs = []
    for arm in args.arms:
        cfg = recipe(args, arm)
        path = check_job(cfg, args.resume)
        module = 'experiments.deformable_band_reparam.audit' if args.audit_only else 'experiments.deformable_band_reparam.train'
        command = [sys.executable, '-u', '-m', module, '--config', str(path)]
        if args.resume:
            command.append('--resume')
        jobs.append((cfg, path, command))
        print(shlex.join(command), flush=True)
    cfg = jobs[0][0]
    print(f"{args.arms}; {cfg['epochs']} epochs EACH ({len(jobs) * cfg['epochs']} arm-epochs).\n"
        'All THREE FreRefine scales: V1 coupled control vs fixed-reference decoupled neighbor gradients.\n'
        'Original gates remain as CENTER coefficient priors. Original FFT/front CA/tail CA/AFEM/source tensors retained.\n'
        'Both arms learn nine samples/band, four channel groups, offsets bounded +/-4 feature pixels.\n'
        'Zero fields -> original source. Nonzero fixed neighbor mass opens initial offset gradients only in decoupled.\n'
        f"Reduced data; five equal families; sigma25 only; patch{cfg['patch_size']}; "
        f"batch{cfg['batch_size']} x accumulate{cfg['accumulate']}; {cfg['updates_per_epoch']} updates/epoch.\n"
        f"Constant LR {cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}; all ACTIVE backbone unfrozen; L1 only.\n"
        'Equal stored AND active parameters; same sampled-value/reference operations, mass=0 vs1; no offset head frozen.\n'
        'Full370 pre-update FP32 identity audit; five-epoch reports/interventions; best+last; no automatic decay/early stop.', flush=True)
    if args.dry_run:
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError('Run directly in terminal; no nohup/pipes')
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT / '.deformable_band_reparam.lock').open('a') as lock:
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
