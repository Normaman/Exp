"""Resume the CURRENT fixed-LR phase with all AdaIR backbone stages trainable.

Separate output, original total epoch ceiling, effective batch8 and native Adam
state retained. No process is stopped and no formal training is auto-launched
by preparation/dry-run. Only the explicit launcher starts training.
"""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import shlex
import subprocess

from .continue_run import ROOT, atomic_save, build_command, file_hash, relocate_callbacks, torch_load
from .adaptation_last_run import GROUPS, load_snapshot, migrate, validate_adapted_checkpoint
from .run import check_gpu_idle

FILES = ("continue_run.py", "continue_train.py", "cached_train.py", "cached_validation.py",
         "adaptation_run.py", "adaptation_train.py", "adaptation_last_run.py",
         "unfreeze_run.py", "unfreeze_train.py")


def migrate_unfreeze(saved, source_cfg, batch_size):
    """No weight/state reset, no new epoch budget, no LR change."""
    if batch_size not in (2, 4, 8):
        raise ValueError("Use batch2/4/8 with an unchanged effective batch8")
    if (source_cfg.get("version") != 3 or source_cfg.get("schedule") != "constant_adaptation" or
            source_cfg["batch_size"] * source_cfg["accumulate"] != 8 or
            source_cfg["source_recipe"]["backbone_scope"] != "decoder_latent"):
        raise RuntimeError("Expected the CURRENT decoder+latent fixed-LR adaptation phase")
    validate_adapted_checkpoint(saved, source_cfg)
    if saved["hyper_parameters"]["model_variant"] != source_cfg["model_variant"]:
        raise RuntimeError("Source model mismatch")
    completed = int(saved["epoch"]) + 1
    remaining = source_cfg["epochs"] - completed
    if remaining < 1:
        raise RuntimeError("The current phase has completed its budget; extending it requires a new explicit decision")
    rates = {g["name"]: g["lr"] for g in saved["optimizer_states"][0]["param_groups"]}
    if set(rates) != set(GROUPS) or set(rates.values()) != {5e-6}:
        raise RuntimeError("Expected uniform5e-6; unfreezing must not silently change learning rates")
    transition = migrate(saved, source_cfg, rates, remaining)
    saved["hyper_parameters"].update(cart_backbone_scope="all", freeze_backbone=False)
    return transition


def command(cfg, path, resume=False):
    argv = build_command(cfg, path, resume=resume)
    argv[argv.index("-m") + 1] = "experiments.local_band_transfer_v2.unfreeze_train"
    return argv


def check_implementation(cfg):
    for name, digest in cfg["source_recipe"]["code_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise RuntimeError(f"Original implementation changed: {name}")
    for name, digest in cfg["source_recipe"]["lists_sha256"].items():
        if file_hash(Path(cfg["source_recipe"]["lists_root"]) / name) != digest:
            raise RuntimeError(f"Training lists changed: {name}")
    for name, digest in cfg["continuation_code_sha256"].items():
        if file_hash(Path(__file__).parent / name) != digest:
            raise RuntimeError(f"Continuation implementation changed: {name}")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", default="fre-replace-v2-adapt-last-uniform5e6-50-v1")
    p.add_argument("--tag", default="fre-replace-v2-unfreeze-all-uniform5e6-v1")
    p.add_argument("--batch-size", type=int, choices=(2, 4, 8), default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def execute(args):
    for name in (args.source_run, args.tag):
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Use safe single-directory run names")
    directory = ROOT / "experiment_results/fre_replace_v2" / args.tag
    out = ROOT / "experiment_checkpoints" / args.tag
    path = directory / "continuation.json"
    if path.exists():
        cfg = json.loads(path.read_text())
        if (not cfg.get("full_unfreeze") or cfg["source_run"] != args.source_run or
                cfg["batch_size"] != args.batch_size):
            raise RuntimeError("Prepared full-unfreeze recipe differs; use a fresh tag")
        if not args.resume and (out / "last.ckpt").exists():
            raise RuntimeError("Full-unfreeze training already started; use --resume")
    else:
        if args.resume:
            raise RuntimeError("No prepared full-unfreeze phase")
        for target in (directory, out, ROOT / "experiment_logs" / args.tag):
            if target.exists() and any(target.iterdir()):
                raise RuntimeError(f"Refusing nonempty output: {target}")
        source_record = ROOT / "experiment_results/fre_replace_v2" / args.source_run / "continuation.json"
        source_cfg = json.loads(source_record.read_text())
        check_implementation(source_cfg)
        source_dir = Path(source_cfg["checkpoint_directory"])
        source = source_dir / "last.ckpt"
        if not source.exists():
            # No completed adaptation epoch yet: carry its pinned native start.
            source = Path(source_cfg["prepared_checkpoint"])
        saved, digest = load_snapshot(source)
        transition = migrate_unfreeze(saved, source_cfg, args.batch_size)
        best = list(source_dir.glob("best-macro-*.ckpt"))
        if len(best) != 1:
            raise RuntimeError("Expected exactly one authoritative historical macro-best")
        old = copy.deepcopy(source_cfg["source_recipe"])
        old.update(backbone_scope="all", lr=5e-6, backbone_lr=5e-6, new_module_lr=5e-6)
        cfg = dict(version=3, full_unfreeze=True, source_run=args.source_run,
            run_name=args.tag, model_variant=source_cfg["model_variant"], source_recipe=old,
            source_checkpoint=str(source), source_checkpoint_sha256=digest,
            source_best=str(best[0]), source_best_sha256=file_hash(best[0]),
            source_record_sha256=file_hash(source_record), transition=transition,
            schedule="constant_adaptation", epochs=source_cfg["epochs"], batch_size=args.batch_size,
            accumulate=8 // args.batch_size, checkpoint_directory=str(out),
            prepared_checkpoint=str(directory / "prepared-resume.ckpt"),
            report_path=str(directory / "adaptation-history.json"),
            continuation_code_sha256={n: file_hash(Path(__file__).parent / n) for n in FILES},
            reference_cache=copy.deepcopy(source_cfg["reference_cache"]))
    check_implementation(cfg)
    if args.resume:
        validate_adapted_checkpoint(torch_load(out / "last.ckpt"), cfg)
    argv = command(cfg, path, args.resume)
    print(json.dumps(cfg["transition"], indent=2), flush=True)
    print(f"FULL AdaIR backbone trainable; batch{cfg['batch_size']} x accumulation{cfg['accumulate']}; "
          f"effective8, 384 updates/epoch; ALL LRs5e-6; existing total ceiling{cfg['epochs']} retained.", flush=True)
    print("Source: " + cfg["source_checkpoint"], flush=True)
    print(shlex.join(argv), flush=True)
    if args.dry_run:
        return
    with (ROOT / ".fre_replace_v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_gpu_idle()
        if not path.exists():
            saved, digest = load_snapshot(cfg["source_checkpoint"])
            historical, best_digest = load_snapshot(cfg["source_best"])
            if digest != cfg["source_checkpoint_sha256"] or best_digest != cfg["source_best_sha256"]:
                raise RuntimeError("Source changed while preparing; retry once old training has stopped")
            source_record = ROOT / "experiment_results/fre_replace_v2" / args.source_run / "continuation.json"
            if file_hash(source_record) != cfg["source_record_sha256"]:
                raise RuntimeError("Source recipe changed while preparing")
            if migrate_unfreeze(saved, json.loads(source_record.read_text()), args.batch_size) != cfg["transition"]:
                raise RuntimeError("Source transition changed")
            source_dir = Path(cfg["source_best"]).parent
            relocate_callbacks(saved, source_dir, out)
            relocate_callbacks(historical, source_dir, out)
            atomic_save(cfg["prepared_checkpoint"], saved)
            atomic_save(out / Path(cfg["source_best"]).name, historical)
            with path.open("x") as stream:
                json.dump(cfg, stream, indent=2)
                stream.write("\n")
        if not args.prepare_only:
            subprocess.run(argv, cwd=ROOT, check=True)


def main():
    execute(parser().parse_args())


if __name__ == "__main__":
    main()
