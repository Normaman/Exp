"""Portable offline queue. Adapts paths, not the model or cosine recipe.

Dry runs create no configurations, checkpoints, or training processes.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("control", "proposal")


def default_train_root():
    if os.environ.get("ADAIR_TRAIN_ROOT"):
        return Path(os.environ["ADAIR_TRAIN_ROOT"])
    server = Path("/root/autodl-tmp/data_reduced/Train")
    try:
        if server.is_dir():
            return server
    except PermissionError:
        pass
    return ROOT / "data_reduced/Train"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-root", type=Path, default=default_train_root())
    p.add_argument("--lists-root", type=Path, default=os.environ.get("ADAIR_LISTS_ROOT"))
    p.add_argument("--init-ckpt", type=Path, default=Path(os.environ.get("ADAIR_INIT_CKPT", ROOT / "ckpt/adair5d.ckpt")))
    p.add_argument("--tag", default=os.environ.get("ADAIR_TAG", "fre-replace-v2"))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=os.environ.get("ADAIR_ARMS", "proposal").split())
    p.add_argument("--epochs", type=int, default=int(os.environ.get("ADAIR_EPOCHS", 20)))
    p.add_argument("--seed", type=int, default=int(os.environ.get("ADAIR_SEED", 20261201)))
    p.add_argument("--samples-per-epoch", type=int, default=3072)
    p.add_argument("--patch-size", type=int, default=192)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulate-grad-batches", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--backbone-lr", type=float, default=2e-6)
    p.add_argument("--new-module-lr", type=float, default=5e-5)
    p.add_argument("--backbone-scope", choices=("decoder_latent", "all"), default="decoder_latent")
    p.add_argument("--resume", action="store_true", help="Resume last.ckpt including optimizer/scheduler; retain total epochs/tag/recipe.")
    p.add_argument("--dry-run", action="store_true", default=os.environ.get("ADAIR_DRY_RUN") == "1")
    p.add_argument("--preflight-only", action="store_true", help="CPU dataset/split/pair checks only, without output files or model training.")
    return p


def recipe(args):
    for name in ("epochs", "samples_per_epoch", "patch_size", "batch_size", "accumulate_grad_batches"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.num_workers < 0 or args.patch_size % 8:
        raise ValueError("num_workers must be nonnegative; patch-size must be divisible by 8")
    if args.samples_per_epoch % (args.batch_size * args.accumulate_grad_batches):
        raise ValueError("samples-per-epoch must divide into complete accumulated optimizer updates")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.backbone_lr, args.new_module_lr)):
        raise ValueError("Learning rates must be finite and positive")
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        raise ValueError("tag must be one safe directory name")
    if not args.arms or len(set(args.arms)) != len(args.arms) or not set(args.arms) <= set(ARMS):
        raise ValueError("Use distinct supported arms")
    train = args.train_root.resolve(strict=True)
    lists = (args.lists_root or train.parent / "lists").resolve(strict=True)
    ckpt = args.init_ckpt.resolve(strict=True)
    for name in ("Denoise", "Derain/rainy", "Derain/gt", "Dehaze/synthetic", "Dehaze/original", "Deblur/blur", "Deblur/sharp", "Enhance/low", "Enhance/gt"):
        if not (train / name).is_dir():
            raise FileNotFoundError(f"Missing training directory: {train / name}")
    list_names = ("noisy/denoise.txt", "rainy/rainTrain.txt", "hazy/hazy_outside.txt")
    for name in list_names:
        if not (lists / name).is_file():
            raise FileNotFoundError(f"Missing training list: {lists / name}")
    if not ckpt.is_file() or ckpt.stat().st_size == 0:
        raise ValueError(f"Invalid initialization checkpoint: {ckpt}")
    sources = ["train_experiment.py", "utils/dataset_utils.py", "utils/model_factory.py",
               "net/model_original.py", "net/model_cart.py", "net/model_frequency_expert_ablation.py",
               "utils/cart_backbone_scope.py", "utils/schedulers.py",
               "experiments/local_band_transfer_v2/model.py", "experiments/local_band_transfer_v2/operators.py",
               "experiments/local_band_transfer_v2/run.py"]
    code = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}
    list_hashes = {name: hashlib.sha256((lists / name).read_bytes()).hexdigest() for name in list_names}
    return dict(version=1, train_root=str(train), lists_root=str(lists), init_ckpt=str(ckpt),
                init_size=ckpt.stat().st_size, init_mtime_ns=ckpt.stat().st_mtime_ns,
                epochs=args.epochs, seed=args.seed, samples_per_epoch=args.samples_per_epoch,
                patch_size=args.patch_size, batch_size=args.batch_size, accumulate=args.accumulate_grad_batches,
                num_workers=args.num_workers, lr=args.lr, backbone_lr=args.backbone_lr,
                new_module_lr=args.new_module_lr, backbone_scope=args.backbone_scope,
                schedule="cosine", precision="bf16-mixed", validation_fraction=.1,
                sampling="uniform_restoration", tasks=["denoise_25", "derain", "dehaze", "deblur", "enhance"],
                loss="L1", code_sha256=code, lists_sha256=list_hashes)


def run_name(args, arm):
    return f"{args.tag}-{arm}-{args.epochs}-seed{args.seed}"


def command(args, cfg, arm):
    train = Path(cfg["train_root"])
    argv = [sys.executable, "-u", "train_experiment.py", "--model-variant", f"cart_ablation_fre_replace_v2_{arm}",
            "--run-name", run_name(args, arm), "--epochs", str(args.epochs), "--seed", str(args.seed),
            "--samples-per-epoch", str(args.samples_per_epoch), "--sampling-strategy", "uniform_restoration",
            "--de-type", *cfg["tasks"], "--patch-size", str(args.patch_size),
            "--batch-size", str(args.batch_size), "--accumulate-grad-batches", str(args.accumulate_grad_batches),
            "--num-workers", str(args.num_workers), "--precision", "bf16-mixed", "--deterministic", "warn",
            "--warmup-epochs", "0", "--warmup-start-lr", "0", "--lr", str(args.lr),
            "--cart-backbone-lr", str(args.backbone_lr), "--new-module-lr", str(args.new_module_lr),
            "--cart-backbone-scope", args.backbone_scope, "--cart-train-scope", "frequency",
            "--cart-task-weight", "0", "--cart-balance-weight", "0", "--validation-fraction", ".1",
            "--validation-batch-size", "1", "--validation-regression-penalty", "0", "--checkpoint-policy", "compact",
            "--reference-backbone", cfg["init_ckpt"], "--data-file-dir", cfg["lists_root"] + "/"]
    for option, folder in (("denoise", "Denoise"), ("derain", "Derain"), ("dehaze", "Dehaze"), ("gopro", "Deblur"), ("enhance", "Enhance")):
        argv += [f"--{option}-dir", str(train / folder) + "/"]
    if args.resume:
        argv += ["--resume", str(ROOT / "experiment_checkpoints" / run_name(args, arm) / "last.ckpt")]
    else:
        argv += ["--init-backbone", cfg["init_ckpt"]]
    return argv


def check_existing(args, cfg, arm):
    name = run_name(args, arm)
    record = ROOT / "experiment_results/fre_replace_v2" / name / "configuration.json"
    outputs = (ROOT / "experiment_checkpoints" / name, ROOT / "experiment_logs" / name)
    if args.resume:
        if not record.is_file() or json.loads(record.read_text()) != dict(cfg, arm=arm):
            raise RuntimeError(f"Resume recipe missing/changed: {record}. Keep the same recipe or use a fresh tag.")
        if not (outputs[0] / "last.ckpt").is_file():
            raise FileNotFoundError(f"No completed-epoch resume checkpoint: {outputs[0] / 'last.ckpt'}")
    elif record.exists() or any(path.exists() and any(path.iterdir()) for path in outputs):
        raise RuntimeError(f"Run already exists: {name}; use --resume or a fresh --tag, never overwrite it.")
    return record


def check_gpu_idle():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                            check=True, capture_output=True, text=True)
    if result.stdout.strip():
        raise RuntimeError(f"GPU has active compute processes; no process was stopped:\n{result.stdout}")


def preflight(argv):
    import random
    import numpy as np
    import torch
    from train_experiment import build_parser
    from utils.dataset_utils import AdaIRTrainDataset, TASK_NAMES
    opts = build_parser().parse_args(argv[3:])
    random.seed(opts.seed); np.random.seed(opts.seed); torch.manual_seed(opts.seed)
    for split in ("train", "validation"):
        opts.dataset_split = split
        dataset = AdaIRTrainDataset(opts)
        checked = set()
        for index, sample in enumerate(dataset.sample_ids):
            task = sample["de_type"]
            if task not in checked:
                _, degraded, clean = dataset[index]
                if degraded.shape != clean.shape or not torch.isfinite(degraded).all() or not torch.isfinite(clean).all():
                    raise RuntimeError(f"Invalid real pair: {split}, {sample}")
                checked.add(task)
        if checked != {1, 3, 4, 5, 6}:
            raise RuntimeError(f"Missing five-task samples: {split}, {checked}")
        print(f"CPU preflight {split}: read valid pairs for {[TASK_NAMES[t] for t in sorted(checked)]}", flush=True)


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    cfg = recipe(args)
    jobs = [(arm, check_existing(args, cfg, arm), command(args, cfg, arm)) for arm in args.arms]
    print(f"Train={cfg['train_root']}; lists={cfg['lists_root']}; init={cfg['init_ckpt']}", flush=True)
    print(f"{args.samples_per_epoch // args.batch_size} batches/epoch; "
          f"{args.samples_per_epoch // (args.batch_size * args.accumulate_grad_batches)} updates/epoch; "
          "L1 only; five equal-probability task families; sigma25 only.", flush=True)
    print(f"Backbone={args.backbone_scope}; soft cutoffs FIXED at 0.12; no AFEM/Star/TKSA. "
          f"LRs={args.backbone_lr:g}/{args.lr:g}/{args.new_module_lr:g}; COSINE over {args.epochs} epochs (not constant).", flush=True)
    for arm, _, argv in jobs:
        print(f"[{arm}] {shlex.join(argv)}", flush=True)
    if args.dry_run:
        return
    if args.preflight_only:
        preflight(jobs[0][2])
        return
    with (ROOT / ".fre_replace_v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm, record, argv in jobs:
            check_gpu_idle()
            check_existing(args, cfg, arm)
            if not args.resume:
                record.parent.mkdir(parents=True, exist_ok=True)
                with record.open("x") as stream:
                    json.dump(dict(cfg, arm=arm), stream, indent=2)
                    stream.write("\n")
            subprocess.run(argv, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
