"""Fork the CURRENT50-epoch continuation to batch8 + guarded reference cache.

Does not re-anchor LR again, retrain from epoch6, or alter source run files.
"""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
from .continue_run import ROOT, file_hash, torch_load, atomic_save, relocate_callbacks, build_command
from .run import check_gpu_idle

FILES = ("continue_run.py", "continue_train.py", "batch8_run.py", "cached_train.py", "cached_validation.py")


def cached_command(cfg, path, resume=False):
    argv = build_command(cfg, path, resume=resume)
    argv[argv.index("-m") + 1] = "experiments.local_band_transfer_v2.cached_train"
    return argv


def migrate(saved, source_cfg):
    completed = int(saved["epoch"]) + 1
    old = source_cfg["source_recipe"]
    updates = old["samples_per_epoch"] // (source_cfg["batch_size"] * source_cfg["accumulate"])
    if (saved["global_step"] != completed * updates or completed >= source_cfg["epochs"] or
            saved["lr_schedulers"][0]["max_epochs"] != source_cfg["epochs"] or
            saved["lr_schedulers"][0]["last_epoch"] != completed):
        raise RuntimeError("Source epoch/update/scheduler mismatch")
    progress = saved["loops"]["fit_loop"]["epoch_loop.batch_progress"]
    if not progress["is_last_batch"] or progress["current"]["completed"] != old["samples_per_epoch"] // source_cfg["batch_size"]:
        raise RuntimeError("Source is not a complete epoch")
    # Nothing about LR, moments, model tensors, or native loop counters changes.
    return dict(completed_epochs=completed, global_step=saved["global_step"],
                current_group_lrs=[g["lr"] for g in saved["optimizer_states"][0]["param_groups"]],
                lr_policy="unchanged_existing_50_epoch_cosine")


def command(cfg, path, resume=False):
    argv = build_command(cfg, path, resume=resume)
    argv[3] = "experiments.local_band_transfer_v2.cached_train"
    return argv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", default="fre-replace-v2-b4-total50-proposal-50-seed20261201")
    p.add_argument("--tag", default="fre-replace-v2-b8-cache-total50")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    for name in (args.source_run, args.tag):
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Use safe single-directory names")
    source_record = ROOT / "experiment_results/fre_replace_v2" / args.source_run / "continuation.json"
    source_cfg = json.loads(source_record.read_text())
    old = source_cfg["source_recipe"]
    if source_cfg["batch_size"] * source_cfg["accumulate"] != 8 or source_cfg["epochs"] != 50:
        raise RuntimeError("Expected the current effective-batch8,total50 source")
    for name, expected in old["code_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise RuntimeError(f"Original code changed: {name}")
    for name, expected in source_cfg["continuation_code_sha256"].items():
        if file_hash(Path(__file__).parent / name) != expected:
            raise RuntimeError(f"Source continuation code changed: {name}")
    for name, expected in old["lists_sha256"].items():
        if file_hash(Path(old["lists_root"]) / name) != expected:
            raise RuntimeError(f"Training lists changed: {name}")
    source_dir = Path(source_cfg["checkpoint_directory"])
    source = source_dir / "last.ckpt"
    saved = torch_load(source)
    if saved["hyper_parameters"]["model_variant"] != source_cfg["model_variant"]:
        raise RuntimeError("Source model mismatch")
    transition = migrate(saved, source_cfg)
    name = f"{args.tag}-proposal-50-seed{old['seed']}"
    directory = ROOT / "experiment_results/fre_replace_v2" / name
    out = ROOT / "experiment_checkpoints" / name
    path = directory / "continuation.json"
    best = list(source_dir.glob("best-macro-*.ckpt"))
    if len(best) != 1:
        raise RuntimeError("Expected one authoritative source macro-best")
    cfg = dict(version=2, run_name=name, model_variant=source_cfg["model_variant"], source_recipe=old,
               epochs=50, batch_size=8, accumulate=1, checkpoint_directory=str(out),
               prepared_checkpoint=str(directory / "prepared-resume.ckpt"), transition=transition,
               source_checkpoint=str(source), source_checkpoint_sha256=file_hash(source),
               source_record_sha256=file_hash(source_record), source_best_sha256=file_hash(best[0]),
               continuation_code_sha256={n: file_hash(Path(__file__).parent / n) for n in FILES},
               reference_cache=dict(directory=str(directory / "reference-cache"), reference=old["init_ckpt"],
                    protocol={k: old[k] for k in ("seed", "patch_size", "precision", "validation_fraction", "tasks", "train_root", "lists_root", "lists_sha256")}))
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise RuntimeError("Existing batch8/cache recipe differs; do not overwrite it")
    elif args.resume or (out.exists() and any(out.iterdir())):
        raise RuntimeError("Missing configuration or nonempty target checkpoint directory")
    if args.resume and not (out / "last.ckpt").is_file():
        raise FileNotFoundError(out / "last.ckpt")
    if not args.resume and (out / "last.ckpt").is_file() and not args.prepare_only:
        raise RuntimeError("Batch8 training already started; use --resume")
    resume_completed = int(torch_load(out / "last.ckpt")["epoch"]) + 1 if args.resume else transition["completed_epochs"]
    print(f"Native resume epoch {resume_completed+1}/50; batch8, accumulation1, "
          "384 batches AND updates/epoch; complete validation, guarded fixed-reference cache.", flush=True)
    argv = cached_command(cfg, path, args.resume)
    print(shlex.join(argv), flush=True)
    if args.dry_run:
        return
    with (ROOT / ".fre_replace_v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_gpu_idle()
        if not path.exists():
            relocate_callbacks(saved, source_dir, out)
            saved["fre_replace_v2_batch8_cache"] = transition
            atomic_save(cfg["prepared_checkpoint"], saved)
            best_saved = torch_load(best[0])
            relocate_callbacks(best_saved, source_dir, out)
            atomic_save(out / best[0].name, best_saved)
            with path.open("x") as stream:
                json.dump(cfg, stream, indent=2)
                stream.write("\n")
        if not args.prepare_only:
            subprocess.run(argv, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
