"""Isolated progressive-transfer study; never alters the direct-switch run."""
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from experiments.directional_band_recovery import run as direct
from experiments.afr_fre.foreground import terminal_command
from experiments.coherent_band_recovery.training import identity
from utils.evaluation_progress import atomic_json, file_digest

ROOT = direct.ROOT


def directories(cfg):
    return (ROOT / 'experiment_results/directional_band_takeover' / cfg['tag'] / cfg['arm'],
            ROOT / 'experiment_checkpoints' / (cfg['tag'] + '-' + cfg['arm']))


def parser():
    p = direct.parser()
    p.description = __doc__
    p.set_defaults(tag='directional-takeover-v1', arms=['directional'])
    p.add_argument('--transition-epochs', type=int, default=5)
    p.add_argument('--mix-start', type=float, default=.1)
    p.add_argument('--feature-weight', type=float, default=.01)
    p.add_argument('--prepared-from', type=Path)
    return p


def recipe(args, arm):
    cfg = direct.recipe(args, arm)
    if not 0 <= args.transition_epochs < args.epochs:
        raise ValueError('Transition must leave at least one pure-new epoch')
    if args.transition_epochs * cfg['updates_per_epoch'] == 1:
        raise ValueError('Transition requires at least two optimizer updates')
    if not math.isfinite(args.mix_start) or not 0 < args.mix_start <= 1:
        raise ValueError('mix-start must be in (0,1]')
    if not math.isfinite(args.feature_weight) or args.feature_weight < 0:
        raise ValueError('Finite nonnegative feature weight required')
    cfg.update(study='directional_band_takeover', takeover_schema=1,
        transition_epochs=args.transition_epochs, mix_start=args.mix_start,
        feature_weight=args.feature_weight, prepared_from=None,
        loss='final L1 + decaying same-student-input full-Fre feature L1 during takeover ONLY',
        checkpoint_selection='PURE new path only, including transition epochs',
        inference_architecture='UNCHANGED directional_band_recovery; no old Fre or teacher tensors',
        code_sha256={**cfg['code_sha256'], **{str(p.relative_to(ROOT)):file_digest(p)
            for p in (ROOT/'experiments/directional_band_takeover').glob('*.py')},
            **{name:file_digest(ROOT/name) for name in (
                'scripts/run_directional_band_takeover.sh',
                'scripts/run_directional_band_takeover_server.sh',
                'scripts/evaluate_directional_band_takeover.sh')}})
    if args.prepared_from:
        if len(args.arms) != 1:
            raise ValueError('--prepared-from applies to exactly one selected arm')
        from .prepare import checked_upstream
        path, old_cfg, _ = checked_upstream(args.prepared_from, cfg)
        cfg.update(prepared_from=str(path), prepared_from_sha256=file_digest(path),
                   prepared_from_recipe_sha256=identity(old_cfg))
    return cfg


def check_job(cfg, resume):
    results, weights = directories(cfg)
    path = results/'configuration.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError('Changed recipe; choose a NEW tag')
    if not path.exists() and ((results.exists() and any(results.iterdir())) or
                              (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError('Unrecognized files; refusing overwrite')
    if resume and (not path.exists() or not (weights/'last.ckpt').exists()):
        raise RuntimeError('No native completed-epoch takeover checkpoint')
    if not resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError('Existing weights; use --resume')
    return path


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    if args.resume and args.prepare_only:
        raise ValueError('Resume never prepares again')
    jobs = []
    for arm in args.arms:
        cfg = recipe(args, arm)
        path = check_job(cfg, args.resume)
        command = [sys.executable, '-u', '-m', 'experiments.directional_band_takeover.train', '--config', str(path)]
        if args.resume:
            command.append('--resume')
        if args.prepare_only:
            command.append('--prepare-only')
        jobs.append((cfg, path, command))
        print(shlex.join(command), flush=True)
    cfg = jobs[0][0]
    print(f"{args.arms}: {cfg['epochs']} NEW epochs EACH; {cfg['transition_epochs']} transition + "
        f"{cfg['epochs']-cfg['transition_epochs']} pure-new epochs.\n"
        f"Mix {cfg['mix_start']:g}->1; same-input feature weight {cfg['feature_weight']:g}->0; "
        'both scheduled by optimizer update, not validation results.\n'
        'UNCHANGED new restoration operator. Old Fre used ONLY as temporary frozen-parameter scaffold.\n'
        'PURE new path is validated every epoch and solely selects best; mixed validation is separate.\n'
        f"{cfg['updates_per_epoch']} updates/epoch; patch{cfg['patch_size']}; "
        f"batch{cfg['batch_size']} x accumulate{cfg['accumulate']}; all active backbone unfrozen.\n"
        f"Constant LR {cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}; no auto-stop/decay.\n"
        'Fresh formal AdamW; old direct-switch run untouched. PRE-training preparation may be explicitly reused.', flush=True)
    if args.dry_run:
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError('Run directly in terminal; no nohup/pipes')
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/'.directional_band_takeover.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cfg, path, command in jobs:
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
