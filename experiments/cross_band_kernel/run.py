"""Foreground-only launch. This module does nothing until explicitly invoked."""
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
from experiments.afr_fre.foreground import terminal_command
from experiments.afr_fre.run import SOURCES as OLD_SOURCES, LISTS

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAME = "ckpt/cross-band-kernel-source-afem-best26.pt"
DEPENDENCIES = (
    "experiments/bottleneck_afem/model.py", "experiments/bottleneck_afem/operators.py",
    "experiments/adaptive_kernel/operators.py", "experiments/star_encoder_transfer/model.py",
    "experiments/star_encoder/model.py", "experiments/star_encoder/operators.py",
    "experiments/soft_tksa/model.py", "experiments/sparse_attention/operators.py",
    "net/model_cart.py", "net/model_frequency_expert_ablation.py",
    "experiments/afr_fre/resume_safe.py", "experiments/afr_fre/foreground.py",
)


def sources():
    return sorted(set(OLD_SOURCES + DEPENDENCIES + tuple(
        str(p.relative_to(ROOT)) for p in (ROOT/"experiments/cross_band_kernel").glob("*.py"))))


def directories(cfg):
    return (ROOT/"experiment_results/cross_band_kernel"/cfg["tag"]/cfg["arm"],
            ROOT/"experiment_checkpoints"/(cfg["tag"]+"-"+cfg["arm"]))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="cross-band-kernel-4090-v1")
    p.add_argument("--arm", choices=("full", "dynamic"), default="full")
    p.add_argument("--init-ckpt", type=Path, default=ROOT/SOURCE_NAME)
    p.add_argument("--train-root", type=Path, default=Path("/root/autodl-tmp/data_reduced/Train"))
    p.add_argument("--lists-root", type=Path, default=Path("/root/autodl-tmp/data_reduced/lists"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--samples-per-epoch", type=int, default=3072)
    p.add_argument("--patch-size", type=int, default=192)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accumulate-grad-batches", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--backbone-lr", type=float, default=5e-6)
    p.add_argument("--retained-lr", type=float, default=1e-5)
    p.add_argument("--new-module-lr", type=float, default=5e-5)
    p.add_argument("--fit-updates", type=int, default=512)
    p.add_argument("--fit-lr", type=float, default=2e-4)
    p.add_argument("--fit-eval-interval", type=int, default=128)
    p.add_argument("--precision", choices=("bf16-mixed", "32-true"), default="bf16-mixed")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    return p


def recipe(args):
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        raise ValueError("Safe single-component tag required")
    if min(args.epochs, args.samples_per_epoch, args.patch_size, args.batch_size,
           args.accumulate_grad_batches, args.fit_eval_interval) < 1 or min(args.num_workers, args.fit_updates) < 0:
        raise ValueError("Invalid count")
    if args.patch_size % 8 or args.samples_per_epoch % (args.batch_size*args.accumulate_grad_batches):
        raise ValueError("Patch divisible by8; complete accumulated updates per epoch required")
    if not all(math.isfinite(x) and x > 0 for x in (args.backbone_lr, args.retained_lr, args.new_module_lr, args.fit_lr)):
        raise ValueError("Positive finite learning rates required")
    train, lists, source = [p.resolve(strict=True) for p in (args.train_root, args.lists_root, args.init_ckpt)]
    for folder in ("Denoise", "Derain/rainy", "Derain/gt", "Dehaze/synthetic", "Dehaze/original",
                   "Deblur/blur", "Deblur/sharp", "Enhance/low", "Enhance/gt"):
        if not (train/folder).is_dir():
            raise FileNotFoundError(train/folder)
    return dict(version=1, tag=args.tag, arm=args.arm, init_ckpt=str(source), source_sha256=file_digest(source),
        train_root=str(train), lists_root=str(lists), epochs=args.epochs, samples_per_epoch=args.samples_per_epoch,
        patch_size=args.patch_size, batch_size=args.batch_size, accumulate=args.accumulate_grad_batches,
        num_workers=args.num_workers, seed=args.seed, backbone_lr=args.backbone_lr, retained_lr=args.retained_lr,
        new_lr=args.new_module_lr, precision=args.precision, fit_updates=args.fit_updates, fit_lr=args.fit_lr,
        fit_eval_interval=args.fit_eval_interval, schedule="constant", loss="L1", validation_fraction=.1,
        tasks=["denoise_25", "derain", "dehaze", "deblur", "enhance"], sampling="uniform_restoration",
        initialization="AFEM-best26 combination; bounded core-only functional migration; fresh formal optimizer",
        lists_sha256={n:file_digest(lists/n) for n in LISTS},
        code_sha256={n:file_digest(ROOT/n) for n in sources()})


def verify_recipe(cfg):
    for name, digest in cfg["code_sha256"].items():
        if file_digest(ROOT/name) != digest:
            raise RuntimeError("Changed implementation: "+name)
    if file_digest(cfg["init_ckpt"]) != cfg["source_sha256"]:
        raise RuntimeError("Changed initialization checkpoint")
    for name, digest in cfg["lists_sha256"].items():
        if file_digest(Path(cfg["lists_root"])/name) != digest:
            raise RuntimeError("Changed data list: "+name)


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    cfg = recipe(args)
    results, checkpoints = directories(cfg)
    path = results/"configuration.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError("Recipe changed; choose a fresh --tag")
    if args.resume and (not path.exists() or not (checkpoints/"last.ckpt").exists()):
        raise RuntimeError("No native completed-epoch checkpoint to resume")
    if not args.resume and checkpoints.exists() and any(checkpoints.iterdir()):
        raise RuntimeError("Existing training weights; use --resume, do not overwrite")
    if not path.exists() and results.exists() and any(results.iterdir()):
        raise RuntimeError("Unrecognized result directory; choose a fresh tag")
    command = [sys.executable, "-u", "-m", "experiments.cross_band_kernel.train", "--config", str(path)]
    if args.resume:
        command.append("--resume")
    print(shlex.join(command), flush=True)
    print(f"THREE recovery cores replaced; soft FFT guide/front CA retained. Start AFEM-best26, NOT failed AFR.\n"
          f"Bounded migration <= {cfg['fit_updates']} updates (not formal epochs), then {cfg['epochs']} NEW formal epochs.\n"
          f"All active backbone unfrozen. Constant LR backbone={cfg['backbone_lr']:g}, retained={cfg['retained_lr']:g}, "
          f"new={cfg['new_lr']:g}. L1 only.\n"
          f"patch{cfg['patch_size']}; batch{cfg['batch_size']} x accumulate{cfg['accumulate']}; "
          f"{cfg['samples_per_epoch']//cfg['batch_size']} batches / "
          f"{cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate'])} updates per epoch.\n"
          "Five equiprobable task families; noise25 only; 10% grouped holdout from reduced train.\n"
          f"Console/history/CSV/best+last: {results} ; {checkpoints}", flush=True)
    if args.dry_run:
        return
    if args.preflight_only:
        import torch
        from experiments.coherent_band_recovery.training import datasets
        from train_experiment import load_model_weights
        from experiments.bottleneck_afem.model import AdaIR as Source
        torch.set_num_threads(2)
        model = Source()
        model.load_state_dict(load_model_weights(Path(cfg["init_ckpt"])), strict=True)
        for split, data in zip(("train", "validation"), datasets(cfg)):
            seen = set()
            for index, sample in enumerate(data.base.sample_ids):
                if sample["de_type"] in seen:
                    continue
                _, image, clean = data[(index,args.seed)] if data.training else data[index]
                if image.shape != clean.shape or not torch.isfinite(image).all() or not torch.isfinite(clean).all():
                    raise RuntimeError("Invalid real pair")
                seen.add(sample["de_type"])
            print(f"CPU {split}: {len(data)} samples; checked real pairs {sorted(seen)}", flush=True)
        print("Source strictly loaded; no training or result files created", flush=True)
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError("Run directly in an interactive terminal, without nohup/pipe/redirection")
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/".cross_band_kernel.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_gpu_idle()
        if not path.exists():
            atomic_json(path, cfg)
        try:
            subprocess.run(terminal_command(command, results/"console.log"), cwd=ROOT, check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
