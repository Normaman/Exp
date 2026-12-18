"""Launch the paired E3 skip experiment from the user's terminal."""

import argparse
import fcntl
import json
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
from . import ARMS

ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = "experiment_checkpoints/hint-stage-encoder-4090-v1-independent/best-macro-018--1.0313.ckpt"
SERVER_TRAIN = Path("/root/autodl-tmp/data_reduced/Train")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="e3-directional-writeback-v1")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    for name in ("init-ckpt", "candidate-ckpt", "train-root", "lists-root"):
        p.add_argument("--" + name, type=Path)
    for name, value in (
        ("epochs", 15), ("samples-per-epoch", 3072), ("patch-size", 192),
        ("batch-size", 2), ("accumulate-grad-batches", 4), ("num-workers", 2),
        ("seed", 20261013),
    ):
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--precision", choices=("bf16-mixed", "32-true"), default="bf16-mixed")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def recipe(args, arm):
    if args.batch_size * args.accumulate_grad_batches != 8:
        raise ValueError("The paired protocol uses effective batch size 8")
    try:
        server = SERVER_TRAIN.is_dir()
    except PermissionError:
        server = False
    train = args.train_root or (SERVER_TRAIN if server else ROOT / "data_reduced/Train")
    candidate = (args.candidate_ckpt or ROOT / CANDIDATE).resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"HINT candidate missing: {candidate}. Pass --candidate-ckpt or run on the server.")
    values = dict(vars(args), arm="full", init_ckpt=args.init_ckpt or default_source(),
                  train_root=train, lists_root=args.lists_root or train.parent / "lists",
                  backbone_lr=args.lr, retained_lr=args.lr, new_module_lr=args.lr,
                  fit_updates=0, fit_lr=args.lr, fit_eval_interval=1)
    cfg = common.recipe(SimpleNamespace(**values))
    cfg.pop("backbone_lr")
    cfg.pop("retained_lr")
    cfg.pop("fit_lr")
    files = (
        "experiments/hint_stage_encoder/operators.py",
        "experiments/hint_stage_encoder/train.py",
        "experiments/afr_fre/train.py",
        "experiments/cross_band_kernel/train.py",
        "experiments/fmr_fre_v2/structure_metrics.py",
    )
    cfg["code_sha256"].update({name: file_digest(ROOT / name) for name in files})
    cfg["code_sha256"].update({
        str(path.relative_to(ROOT)): file_digest(path)
        for path in Path(__file__).parent.glob("*.py")
    })
    cfg.update(arm=arm, study="e3_directional_writeback", candidate_ckpt=str(candidate),
               candidate_sha256=file_digest(candidate), updates_per_epoch=cfg["samples_per_epoch"] // 8,
               initialization="Native AFEM-best26 plus frozen HINT-independent E3, zero output projection",
               trainable_scope="E3 skip write-back only", comparison="scalar versus four local directional weights")
    return cfg


def directories(cfg):
    return (ROOT / "experiment_results/e3_directional_writeback" / cfg["tag"] / cfg["arm"],
            ROOT / "experiment_checkpoints" / (cfg["tag"] + "-" + cfg["arm"]))


def check_job(cfg, resume):
    results, weights = directories(cfg)
    path = results / "configuration.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Recipe changed. Use a new --tag.")
    if not path.exists() and results.exists() and any(results.iterdir()):
        raise ValueError(f"Unrecognized result directory: {results}")
    if resume and (not path.exists() or not (weights / "last.ckpt").is_file()):
        raise ValueError(f"No completed epoch to resume for {cfg['arm']}")
    if not resume and weights.exists() and any(weights.iterdir()):
        raise ValueError(f"Existing weights in {weights}. Select --resume or a new tag.")
    return path


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    if len(set(args.arms)) != len(args.arms):
        raise ValueError("Select distinct arms")
    jobs = [(recipe(args, arm), arm) for arm in args.arms]
    if args.dry_run:
        for cfg, arm in jobs:
            print(f"{arm}: {cfg['epochs']} epochs, {cfg['updates_per_epoch']} updates/epoch, "
                  f"batch {cfg['batch_size']} x {cfg['accumulate']}, patch {cfg['patch_size']}, "
                  f"writer LR {cfg['new_lr']:g}\n"
                  f"AFEM: {cfg['init_ckpt']}\nHINT: {cfg['candidate_ckpt']}", flush=True)
        return

    from experiments.local_band_transfer_v2.run import check_gpu_idle

    with (ROOT / ".e3_directional_writeback.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cfg, arm in jobs:
            path = check_job(cfg, args.resume)
            if args.resume and (path.parent / "complete.json").is_file():
                print(f"{arm} is already complete", flush=True)
                continue
            check_gpu_idle()
            if not path.exists():
                atomic_json(path, cfg)
            cmd = [sys.executable, "-u", "-m", __package__ + ".train", "--config", str(path)]
            if args.resume:
                cmd.append("--resume")
            print(shlex.join(cmd), flush=True)
            subprocess.run(terminal_command(cmd, path.parent / "console.log"), cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
