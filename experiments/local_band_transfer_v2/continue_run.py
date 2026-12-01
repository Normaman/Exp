"""Explicit, audited continuation: keep effective batch and extend cosine LR.

Original checkpoints/configurations are read-only. A separate run inherits the
native optimizer/loop state and the historical macro-best checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

from .run import ROOT, check_gpu_idle


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def torch_load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def extend_checkpoint(saved, *, epochs, source_cfg):
    """Change schedule metadata ONLY; never reset optimizer moments/group LRs.

    The chainable scheduler's future cosine ratios use the new ceiling. Rebasing
    base_lrs makes its closed form agree with the unchanged current group LRs.
    """
    completed = int(saved["epoch"]) + 1
    expected_updates = source_cfg["samples_per_epoch"] // (source_cfg["batch_size"] * source_cfg["accumulate"])
    if not completed < epochs or saved["global_step"] != completed * expected_updates:
        raise RuntimeError("Only a completed-epoch checkpoint with the expected optimizer-update count may migrate")
    fit = saved["loops"]["fit_loop"]
    progress = fit["epoch_loop.batch_progress"]
    if not progress["is_last_batch"] or progress["current"]["completed"] != source_cfg["samples_per_epoch"] // source_cfg["batch_size"]:
        raise RuntimeError("Source is not an epoch-end checkpoint")
    if len(saved["optimizer_states"]) != 1 or len(saved["lr_schedulers"]) != 1:
        raise RuntimeError("Expected exactly one native optimizer and cosine scheduler")
    scheduler = saved["lr_schedulers"][0]
    if scheduler["warmup_epochs"] != 0 or scheduler["max_epochs"] != source_cfg["epochs"]:
        raise RuntimeError("Unsupported source scheduler recipe")
    if scheduler["last_epoch"] != completed:
        raise RuntimeError("Unexpected scheduler/epoch alignment")
    factor = .5 * (1 + math.cos(math.pi * completed / epochs))
    if factor <= 0:
        raise RuntimeError("No remaining cosine interval")
    groups = saved["optimizer_states"][0]["param_groups"]
    old_lrs = [g["lr"] for g in groups]
    floor = scheduler["eta_min"]
    scheduler["max_epochs"] = epochs
    scheduler["base_lrs"] = [floor + (lr - floor) / factor for lr in old_lrs]
    scheduler["_last_lr"] = list(old_lrs)
    for group, base_lr in zip(groups, scheduler["base_lrs"]):
        group["initial_lr"] = base_lr
    saved["hyper_parameters"]["max_epochs"] = epochs
    return dict(completed_epochs=completed, global_step=saved["global_step"],
                current_group_lrs=old_lrs, new_scheduler_max_epochs=epochs,
                new_scheduler_base_lrs=scheduler["base_lrs"], lr_policy="continuous_reanchored_cosine")


def relocate_callbacks(saved, old_dir, new_dir):
    old_dir, new_dir = Path(old_dir).resolve(), Path(new_dir).resolve()
    prefixes = (str(old_dir), str(old_dir.relative_to(ROOT)))

    def remap(value):
        if isinstance(value, dict):
            return {remap(k): remap(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(remap(v) for v in value)
        if isinstance(value, (str, Path)):
            text = str(value)
            for prefix in prefixes:
                if text == prefix or text.startswith(prefix + "/"):
                    return str(new_dir) + text[len(prefix):]
        return value

    saved["callbacks"] = remap(saved.get("callbacks", {}))


def atomic_save(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def build_command(cfg, config_path, *, resume=False):
    old = cfg["source_recipe"]
    train = Path(old["train_root"])
    checkpoint = Path(cfg["checkpoint_directory"]) / "last.ckpt" if resume else Path(cfg["prepared_checkpoint"])
    argv = [sys.executable, "-u", "-m", "experiments.local_band_transfer_v2.continue_train",
            "--continuation-config", str(config_path), "--model-variant", cfg["model_variant"],
            "--run-name", cfg["run_name"], "--epochs", str(cfg["epochs"]), "--seed", str(old["seed"]),
            "--samples-per-epoch", str(old["samples_per_epoch"]), "--sampling-strategy", old["sampling"],
            "--de-type", *old["tasks"], "--patch-size", str(old["patch_size"]),
            "--batch-size", str(cfg["batch_size"]), "--accumulate-grad-batches", str(cfg["accumulate"]),
            "--num-workers", str(old["num_workers"]), "--precision", old["precision"], "--deterministic", "warn",
            "--warmup-epochs", "0", "--warmup-start-lr", "0", "--lr", str(old["lr"]),
            "--cart-backbone-lr", str(old["backbone_lr"]), "--new-module-lr", str(old["new_module_lr"]),
            "--cart-backbone-scope", old["backbone_scope"], "--cart-train-scope", "frequency",
            "--cart-task-weight", "0", "--cart-balance-weight", "0", "--validation-fraction", str(old["validation_fraction"]),
            "--validation-batch-size", "1", "--validation-regression-penalty", "0", "--checkpoint-policy", "compact",
            "--reference-backbone", old["init_ckpt"], "--data-file-dir", old["lists_root"] + "/", "--resume", str(checkpoint)]
    for option, folder in (("denoise", "Denoise"), ("derain", "Derain"), ("dehaze", "Dehaze"), ("gopro", "Deblur"), ("enhance", "Enhance")):
        argv += [f"--{option}-dir", str(train / folder) + "/"]
    return argv


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", default="fre-replace-v2-proposal-20-seed20261201")
    p.add_argument("--tag", default="fre-replace-v2-b4-total50")
    p.add_argument("--epochs", type=int, default=50, help="TOTAL epochs including the completed source epochs")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accumulate-grad-batches", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="Resume a checkpoint written in the NEW continuation directory")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main():
    args = parser().parse_args()
    for name in (args.source_run, args.tag):
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Use safe source-run/tag directory names")
    source_dir = ROOT / "experiment_checkpoints" / args.source_run
    source_record = ROOT / "experiment_results/fre_replace_v2" / args.source_run / "configuration.json"
    old = json.loads(source_record.read_text())
    if args.epochs <= old["epochs"] or min(args.batch_size, args.accumulate_grad_batches) < 1:
        raise ValueError("Extend the original epoch ceiling and use positive batch/accumulation")
    if args.batch_size * args.accumulate_grad_batches != old["batch_size"] * old["accumulate"]:
        raise ValueError("Do not change effective batch or optimizer updates per epoch")
    for name, expected in old["code_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise RuntimeError(f"Original implementation changed: {name}")
    for name, expected in old["lists_sha256"].items():
        if file_hash(Path(old["lists_root"]) / name) != expected:
            raise RuntimeError(f"Training lists changed: {name}")
    source = source_dir / "last.ckpt"
    saved = torch_load(source)
    if saved["hyper_parameters"]["model_variant"] != "cart_ablation_fre_replace_v2_" + old["arm"]:
        raise RuntimeError("Checkpoint/model recipe mismatch")
    scheduler_before = copy.deepcopy(saved["lr_schedulers"][0])
    transition = extend_checkpoint(saved, epochs=args.epochs, source_cfg=old)
    name = f"{args.tag}-{old['arm']}-{args.epochs}-seed{old['seed']}"
    directory = ROOT / "experiment_results/fre_replace_v2" / name
    output = ROOT / "experiment_checkpoints" / name
    config_path = directory / "continuation.json"
    best = list(source_dir.glob("best-macro-*.ckpt"))
    if len(best) != 1:
        raise RuntimeError("Expected exactly one authoritative historical macro-best checkpoint")
    dependencies = ("continue_run.py", "continue_train.py")
    cfg = dict(version=1, run_name=name, model_variant="cart_ablation_fre_replace_v2_" + old["arm"],
               source_recipe=old, source_checkpoint=str(source), source_checkpoint_sha256=file_hash(source),
               source_best=str(best[0]), source_best_sha256=file_hash(best[0]),
               epochs=args.epochs, batch_size=args.batch_size, accumulate=args.accumulate_grad_batches,
               checkpoint_directory=str(output), prepared_checkpoint=str(directory / "prepared-resume.ckpt"),
               transition=transition, source_scheduler=scheduler_before,
               continuation_code_sha256={n: file_hash(Path(__file__).parent / n) for n in dependencies})
    if config_path.exists():
        if json.loads(config_path.read_text()) != cfg:
            raise RuntimeError("Continuation recipe/source/code changed; do not overwrite it")
    elif args.resume:
        raise RuntimeError("No prepared continuation configuration")
    elif output.exists() and any(output.iterdir()):
        raise RuntimeError("Output checkpoint directory already contains files")
    if args.resume and not (output / "last.ckpt").is_file():
        raise FileNotFoundError(output / "last.ckpt")
    if not args.resume and (output / "last.ckpt").exists() and not args.prepare_only:
        raise RuntimeError("Continuation already started; use --resume")
    argv = build_command(cfg, config_path, resume=args.resume)
    print(json.dumps(transition, indent=2), flush=True)
    print(f"Effective batch unchanged; {old['samples_per_epoch']//args.batch_size} batches and "
          f"{old['samples_per_epoch']//(args.batch_size*args.accumulate_grad_batches)} optimizer updates/epoch. "
          f"Resume epoch {transition['completed_epochs']+1}, total ceiling {args.epochs}.", flush=True)
    print(shlex.join(argv), flush=True)
    if args.dry_run:
        return
    with (ROOT / ".fre_replace_v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_gpu_idle()
        directory.mkdir(parents=True, exist_ok=True)
        if not config_path.exists():
            relocate_callbacks(saved, source_dir, output)
            saved["fre_replace_v2_continuation"] = dict(transition, source=str(source))
            atomic_save(cfg["prepared_checkpoint"], saved)
            historical_best = torch_load(best[0])
            relocate_callbacks(historical_best, source_dir, output)
            atomic_save(output / best[0].name, historical_best)
            with config_path.open("x") as stream:
                json.dump(cfg, stream, indent=2)
                stream.write("\n")
        if not args.prepare_only:
            subprocess.run(argv, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
