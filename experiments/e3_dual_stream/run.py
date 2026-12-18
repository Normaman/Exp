"""Run the baseline, fused, and separate E3 stages with the same recipe."""

import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

from experiments.afr_fre.foreground import terminal_command
from experiments.cross_band_kernel import run as common
from experiments.lifting_recovery.run import default_source
from utils.evaluation_progress import atomic_json, file_digest
from . import ARMS

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="e3-dual-stream-v1")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    for name in ("init-ckpt", "train-root", "lists-root"):
        p.add_argument("--" + name, type=Path)
    for name, value in (
        ("epochs", 15), ("samples-per-epoch", 3072), ("patch-size", 192),
        ("batch-size", 2), ("accumulate-grad-batches", 4), ("num-workers", 2),
        ("seed", 20261013),
    ):
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--new-module-lr", type=float, default=1e-4)
    p.add_argument("--precision", choices=("bf16-mixed", "32-true"), default="bf16-mixed")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def recipe(args, arm):
    if args.batch_size * args.accumulate_grad_batches != 8:
        raise ValueError("Use effective batch size 8 across all arms")
    train = args.train_root or ROOT / "data_reduced/Train"
    values = dict(vars(args), arm="full", init_ckpt=args.init_ckpt or default_source(),
                  train_root=train, lists_root=args.lists_root or train.parent / "lists",
                  retained_lr=args.backbone_lr, fit_updates=0, fit_lr=args.new_module_lr,
                  fit_eval_interval=1)
    cfg = common.recipe(SimpleNamespace(**values))
    for key in ("retained_lr", "fit_lr", "fit_eval_interval"):
        cfg.pop(key)
    dependencies = [
        "experiments/e3_directional_writeback/operators.py",
        "experiments/afr_fre/train.py",
        "experiments/cross_band_kernel/train.py",
        "experiments/hint_stage_encoder/train.py",
        "experiments/fmr_fre_v2/structure_metrics.py",
    ]
    dependencies.extend(str(path.relative_to(ROOT)) for path in Path(__file__).parent.glob("*.py"))
    cfg["code_sha256"].update({name: file_digest(ROOT / name) for name in dependencies})
    cfg.update(arm=arm, study="e3_dual_stream", updates_per_epoch=cfg["samples_per_epoch"] // 8,
               trainable_scope="E3, D3 and decoder level 3 input projection",
               initialization="AFEM-best26, zero new residuals, same initial RGB output",
               comparison="native E3, equal-capacity fused and separate E3 outputs")
    return cfg


def directories(cfg):
    return (ROOT / "experiment_results/e3_dual_stream" / cfg["tag"] / cfg["arm"],
            ROOT / "experiment_checkpoints" / (cfg["tag"] + "-" + cfg["arm"]))


def job_path(cfg, resume):
    results, weights = directories(cfg)
    path = results / "configuration.json"
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise ValueError(f"Changed recipe at {path}. Choose a new --tag.")
    elif results.is_dir() and any(results.iterdir()):
        raise ValueError(f"Unknown result directory: {results}")
    if resume and (not path.exists() or not (weights / "last.ckpt").is_file()):
        raise ValueError(f"No completed epoch to resume for {cfg['arm']}")
    if not resume and weights.is_dir() and any(weights.iterdir()):
        raise ValueError(f"Existing checkpoint directory: {weights}. Use --resume or a new tag.")
    return path


def main():
    args = parser().parse_args()
    if len(set(args.arms)) != len(args.arms):
        raise ValueError("Choose distinct arms")
    jobs = [recipe(args, arm) for arm in args.arms]
    for cfg in jobs:
        print(f"{cfg['arm']}: {cfg['epochs']} epochs × {cfg['updates_per_epoch']} updates; "
              f"batch {cfg['batch_size']} × {cfg['accumulate']}; patch {cfg['patch_size']}; "
              f"constant LR {cfg['backbone_lr']:g} / {cfg['new_lr']:g}; AFEM {cfg['init_ckpt']}", flush=True)
    if args.dry_run:
        return

    from experiments.local_band_transfer_v2.run import check_gpu_idle

    with (ROOT / ".e3_dual_stream.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cfg in jobs:
            path = job_path(cfg, args.resume)
            if args.resume and (path.parent / "complete.json").is_file():
                print(f"{cfg['arm']} is already complete", flush=True)
                continue
            check_gpu_idle()
            if not path.exists():
                atomic_json(path, cfg)
            command = [sys.executable, "-u", "-m", __package__ + ".train", "--config", str(path)]
            if args.resume:
                command.append("--resume")
            print(shlex.join(command), flush=True)
            subprocess.run(terminal_command(command, path.parent / "console.log"), cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
