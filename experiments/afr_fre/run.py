"""Explicit offline queue: reduced data, official initialization, no fitting."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from utils.evaluation_progress import atomic_json, file_digest
from .operators import ARMS

ROOT = Path(__file__).resolve().parents[2]
SOURCES = tuple("experiments/afr_fre/" + name for name in
    ("__init__.py", "operators.py", "model.py", "run.py", "train.py", "evaluate.py")) + (
    "net/model_original.py", "utils/model_factory.py", "utils/dataset_utils.py",
    "utils/degradation_utils.py", "utils/image_utils.py", "train_experiment.py",
    "experiments/coherent_band_recovery/training.py",
    "experiments/local_band_transfer_v2/operators.py",
    "experiments/local_band_transfer_v2/cached_validation.py")
LISTS = ("noisy/denoise.txt", "rainy/rainTrain.txt", "hazy/hazy_outside.txt")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="afr-fre-v1")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=["full"])
    p.add_argument("--init-ckpt", type=Path, default=ROOT / "ckpt/adair5d.ckpt")
    p.add_argument("--train-root", type=Path, default=Path(os.environ.get("ADAIR_TRAIN_ROOT", ROOT / "data_reduced/Train")))
    p.add_argument("--lists-root", type=Path)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--samples-per-epoch", type=int, default=3072)
    p.add_argument("--patch-size", type=int, default=192)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulate-grad-batches", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--backbone-lr", type=float, default=5e-6)
    p.add_argument("--new-module-lr", type=float, default=5e-5)
    p.add_argument("--precision", choices=("bf16-mixed", "16-mixed", "32-true"), default="bf16-mixed")
    p.add_argument("--resume", action="store_true", help="Same recipe; restore optimizer and epoch-addressable sampling")
    p.add_argument("--dry-run", action="store_true", help="Print recipe and commands; no files/processes created")
    p.add_argument("--preflight-only", action="store_true", help="CPU real-pair/split checks, no training")
    return p


def recipe(args, arm):
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        raise ValueError("Use a single safe tag component")
    if arm not in ARMS or len(set(args.arms)) != len(args.arms):
        raise ValueError("Invalid/duplicate arms")
    for field in ("epochs", "samples_per_epoch", "patch_size", "batch_size", "accumulate_grad_batches"):
        if getattr(args, field) < 1:
            raise ValueError(field + " must be positive")
    if args.num_workers < 0 or args.patch_size % 8:
        raise ValueError("Nonnegative workers; patch must be divisible by 8")
    if args.samples_per_epoch % (args.batch_size * args.accumulate_grad_batches):
        raise ValueError("Epoch must contain complete accumulated optimizer updates")
    if not all(math.isfinite(v) and v > 0 for v in (args.backbone_lr, args.new_module_lr)):
        raise ValueError("Learning rates must be finite and positive")
    train = args.train_root.resolve(strict=True)
    lists = (args.lists_root or train.parent / "lists").resolve(strict=True)
    initial = args.init_ckpt.resolve(strict=True)
    for folder in ("Denoise", "Derain/rainy", "Derain/gt", "Dehaze/synthetic", "Dehaze/original",
                   "Deblur/blur", "Deblur/sharp", "Enhance/low", "Enhance/gt"):
        if not (train / folder).is_dir():
            raise FileNotFoundError(train / folder)
    if not initial.is_file() or not initial.stat().st_size:
        raise ValueError("Missing/empty official initialization")
    return dict(version=1, tag=args.tag, arm=arm, train_root=str(train), lists_root=str(lists),
        init_ckpt=str(initial), source_sha256=file_digest(initial), epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch, patch_size=args.patch_size, batch_size=args.batch_size,
        accumulate=args.accumulate_grad_batches, num_workers=args.num_workers, seed=args.seed,
        backbone_lr=args.backbone_lr, new_lr=args.new_module_lr, precision=args.precision,
        schedule="constant", loss="L1", validation_fraction=.1, validation_precision="FP32_no_TF32",
        tasks=["denoise_25", "derain", "dehaze", "deblur", "enhance"], sampling="uniform_restoration",
        initialization="official common backbone and output gains; original Fre operators discarded; NO functional fitting",
        code_sha256={n: file_digest(ROOT / n) for n in SOURCES},
        lists_sha256={n: file_digest(lists / n) for n in LISTS})


def directories(cfg):
    name = cfg["tag"] + "-" + cfg["arm"]
    return ROOT / "experiment_results/afr_fre" / cfg["tag"] / cfg["arm"], ROOT / "experiment_checkpoints" / name


def check_existing(cfg, resume):
    results, checkpoints = directories(cfg)
    path = results / "configuration.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError(f"Recipe changed: {path}; use a fresh tag")
    if resume and (not path.is_file() or not (checkpoints / "last.ckpt").is_file()):
        raise RuntimeError("No completed-epoch checkpoint/configuration to resume")
    if not resume and (path.exists() or (checkpoints.exists() and any(checkpoints.iterdir()))):
        raise RuntimeError("Run already exists; use --resume or a fresh --tag")
    if not path.exists() and results.exists() and any(results.iterdir()):
        raise RuntimeError("Unknown nonempty result directory; refusing overwrite")
    return path


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    jobs = []
    for arm in args.arms:
        cfg = recipe(args, arm)
        path = check_existing(cfg, args.resume)
        command = [sys.executable, "-u", "-m", "experiments.afr_fre.train", "--config", str(path)]
        if args.resume:
            command.append("--resume")
        jobs.append((cfg, path, command))
        print(shlex.join(command), flush=True)
    print(f"Reduced data: {jobs[0][0]['train_root']}\nOfficial backbone initialization, THREE complete Fre replacements; "
          f"no old FFT guide/tail CA, no fitting, no experts.\n{args.epochs} epochs/arm; "
          f"{args.samples_per_epoch // args.batch_size} batches/epoch; "
          f"{args.samples_per_epoch // (args.batch_size * args.accumulate_grad_batches)} optimizer updates/epoch; "
          f"patch{args.patch_size}; batch{args.batch_size} x accumulate{args.accumulate_grad_batches}.\n"
          f"ALL backbone unfrozen, constant LR {args.backbone_lr:g}; replacements {args.new_module_lr:g}. "
          "L1, five equiprobable tasks, noise sigma25 only.\n"
          "Initial full crop validation + validation each epoch, best macro + last, reports/audits every5. "
          "No auto-stop or automatic LR changes. Original Fre output scales transferred; NOT original-model equivalent.", flush=True)
    if args.dry_run:
        return
    if args.preflight_only:
        from experiments.coherent_band_recovery.training import datasets
        import torch
        torch.set_num_threads(2)
        for split, ds in zip(("train", "validation"), datasets(jobs[0][0])):
            seen = set()
            for index, sample in enumerate(ds.base.sample_ids):
                task = sample["de_type"]
                if task in seen:
                    continue
                _, image, clean = ds[(index, args.seed)] if ds.training else ds[index]
                if image.shape != clean.shape or not torch.isfinite(image).all() or not torch.isfinite(clean).all():
                    raise RuntimeError("Invalid real training/validation pair")
                seen.add(task)
            print(f"CPU {split} real-pair checks: {sorted(seen)}", flush=True)
        return
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT / ".afr_fre.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cfg, path, command in jobs:
            check_gpu_idle()
            check_existing(cfg, args.resume)
            if not path.exists():
                atomic_json(path, cfg)
            # Complete stdout/stderr retained even after terminal loss. Live
            # terminal output remains available via tee; propagate pipe failure.
            log_path = path.parent / "console.log"
            with log_path.open("a") as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1)
                try:
                    for line in process.stdout:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                        log.write(line)
                        log.flush()
                    status = process.wait()
                except BaseException:
                    if process.poll() is None:
                        process.terminate()
                        process.wait()
                    raise
            if status:
                raise subprocess.CalledProcessError(status, command)


if __name__ == "__main__":
    main()
