"""Offline scripts only: official initialization, independent matched study arms."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys

from .model import ARMS, DEFAULT_ARMS
from .runtime import ROOT, source_digest, data_digest, seal, save_configuration, file_digest, ensure_idle


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="starir-scope-v1")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(DEFAULT_ARMS))
    p.add_argument("--phase", choices=["train", "prepare", "report"], default="train")
    p.add_argument("--init-starir", type=Path, default=ROOT / "ckpt/StarIR-AIO-5D.ckpt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--samples-per-epoch", type=int, default=3072)
    p.add_argument("--patch-size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--precision", choices=["bf16-mixed", "32-true"], default="bf16-mixed")
    p.add_argument("--lr", type=float, default=2e-5, help="All original backbone parameters")
    p.add_argument("--new-lr", type=float, default=1e-4, help="New filter predictor parameters only")
    p.add_argument("--warmup-updates", type=int, default=384)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--hidden", type=int, default=24)
    p.add_argument("--response-limit", type=float, default=.5)
    p.add_argument("--fft-weight", type=float, default=0., help="0: L1-only legacy control; .1: official complex FFT-L1")
    p.add_argument("--train-root", type=Path, default=ROOT / "data_reduced/Train")
    p.add_argument("--list-root", type=Path, default=ROOT / "data_reduced/lists")
    p.add_argument("--dry-run", action="store_true")
    return p


def configurations(a):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.tag):
        raise ValueError("Use a simple tag")
    if min(a.epochs, a.batch_size, a.accumulation, a.samples_per_epoch, a.groups, a.hidden) < 1:
        raise ValueError("Positive budget and model dimensions required")
    if a.patch_size < 32 or a.patch_size % 32 or 48 % a.groups:
        raise ValueError("Patch must be a positive multiple of32; groups must divide48")
    if a.samples_per_epoch % (a.batch_size * a.accumulation) or a.workers < 0 or a.warmup_updates < 0:
        raise ValueError("Invalid epoch sampling/workers/warmup")
    if len(set(a.arms)) != len(a.arms):
        raise ValueError("Duplicate arms")
    for value in (a.lr, a.new_lr, a.response_limit):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Finite positive learning rates and response limit required")
    if not math.isfinite(a.fft_weight) or a.fft_weight < 0:
        raise ValueError("Nonnegative FFT weight required")
    if not a.init_starir.is_file():
        raise FileNotFoundError(a.init_starir)
    common = {k: v for k, v in vars(a).items() if k not in ("arms", "phase", "dry_run")}
    for k in ("train_root", "list_root", "init_starir"):
        common[k] = str(common[k].resolve())
    common.update(version=1, source_sha256=source_digest(), init_sha256=file_digest(a.init_starir),
        schedule="384 default warmup updates then constant; no decay/early stopping",
        sampling="uniform_five; sigma25 only; with replacement; scene-group holdout10%",
        initialization="strict official StarIR; new response output zero; no fitting",
        scope="all weights trainable; arm controls filter coverage; encoder/skips unchanged",
        loss="final L1 + configured complex FFT-L1; no RGB/intermediate/contribution loss",
        updates_per_epoch=a.samples_per_epoch // (a.batch_size * a.accumulation),
        pilot_note="Reduced-data screening, not full-data official reproduction or publication evidence")
    common["data_sha256"] = data_digest(common)
    jobs = []
    for arm in a.arms:
        stem = f"{a.tag}-{arm}-seed{a.seed}"
        folder = ROOT / "experiment_results/starir_filter_scope" / a.tag / arm
        jobs.append(seal(dict(common, arm=arm, coverage={
            "baseline": "original model; no conditional filters",
            "six": "D1/D2: six StarModule filters; original DFFNs",
            "decoder": "D3/D2/D1/refinement: 17 StarModule filters; original DFFNs",
            "joint_shared": "17 blocks, both filters; two heads share content-independent context",
            "joint": "17 blocks, both filters; two heads share local q/v/spectrum context",
        }[arm], result_dir=str(folder),
                             checkpoint_dir=str(ROOT / "experiment_checkpoints" / stem),
                             log_dir=str(ROOT / "experiment_logs" / stem))))
    return jobs


def main():
    args = parser().parse_args()
    for cfg in configurations(args):
        path = Path(cfg["result_dir"]) / "configuration.json"
        command = [sys.executable, "-u", "-m", "experiments.starir_filter_scope.train", "--configuration", str(path)]
        print(shlex.join(command), flush=True)
        print(json.dumps({k: cfg[k] for k in ("arm", "epochs", "patch_size", "lr", "new_lr", "fft_weight", "updates_per_epoch")}), flush=True)
        if args.dry_run:
            continue
        if args.phase == "report":
            for p in sorted(path.parent.glob("full-validation-*.json")):
                report = json.loads(p.read_text())
                print(p.name, report["score"], report["metrics"])
            continue
        if args.phase == "train":
            ensure_idle()
        path.parent.mkdir(parents=True, exist_ok=True)
        with (path.parent / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            save_configuration(path, cfg)
            if args.phase == "train":
                subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
