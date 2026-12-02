"""Fork V2 last (or explicitly best) into a fixed-LR joint-adaptation phase.

No source files/checkpoints are changed. No processes are stopped. Additional
epochs are counted FROM the selected checkpoint, not from the current run end.
"""
import argparse
import copy
import fcntl
import json
import math
from pathlib import Path
import shlex
import subprocess

from .continue_run import ROOT, atomic_save, build_command, file_hash, relocate_callbacks, torch_load
from .run import check_gpu_idle

FILES = ("continue_run.py", "continue_train.py", "cached_train.py", "cached_validation.py",
         "adaptation_run.py", "adaptation_train.py", "adaptation_last_run.py")
GROUPS = ("frequency_shared", "new_modules", "main_backbone")


def select_source(directory, selection):
    best = list(Path(directory).glob("best-macro-*.ckpt"))
    if len(best) != 1:
        raise RuntimeError("Expected exactly one authoritative source macro-best")
    if selection not in {"last", "best"}:
        raise ValueError("Source checkpoint must be last or best")
    source = Path(directory) / "last.ckpt" if selection == "last" else best[0]
    if not source.is_file() or not source.stat().st_size:
        raise FileNotFoundError(source)
    return source, best[0]


def load_snapshot(path):
    """Reject a source updated during reading; never pin mismatched weights/hash."""
    digest = file_hash(path)
    saved = torch_load(path)
    if file_hash(path) != digest:
        raise RuntimeError("Source changed while reading; retry after the source training stops")
    return saved, digest


def migrate(saved, cfg, rates, additional_epochs):
    """Change LR/schedule metadata only; keep weights, moments and loop counts."""
    completed = int(saved["epoch"]) + 1
    draws = cfg["source_recipe"]["samples_per_epoch"]
    batch, accumulate = cfg["batch_size"], cfg["accumulate"]
    if additional_epochs < 1 or draws % (batch * accumulate):
        raise ValueError("Positive additional epochs and complete update budgets required")
    if not 0 < completed <= cfg["epochs"] or saved["global_step"] != completed * draws // (batch * accumulate):
        raise RuntimeError("Unexpected epoch/update alignment")
    progress = saved["loops"]["fit_loop"]["epoch_loop.batch_progress"]
    if not progress["is_last_batch"] or progress["current"]["completed"] != draws // batch:
        raise RuntimeError("Only completed-epoch checkpoints may start adaptation")
    if len(saved["optimizer_states"]) != 1 or len(saved["lr_schedulers"]) != 1:
        raise RuntimeError("Expected one native optimizer/scheduler")
    scheduler = saved["lr_schedulers"][0]
    if scheduler["last_epoch"] != completed or scheduler["max_epochs"] != cfg["epochs"]:
        raise RuntimeError("Source scheduler alignment changed")
    groups = saved["optimizer_states"][0]["param_groups"]
    if tuple(g.get("name") for g in groups) != GROUPS or set(rates) != set(GROUPS):
        raise RuntimeError("Unexpected optimizer groups")
    if not all(math.isfinite(v) and v > 0 for v in rates.values()):
        raise ValueError("All group learning rates must be finite/positive")
    previous = {g["name"]: g["lr"] for g in groups}
    for g in groups:
        g["lr"] = g["initial_lr"] = rates[g["name"]]
    target = completed + additional_epochs
    scheduler.update(max_epochs=target, warmup_epochs=0,
                     base_lrs=[g["lr"] for g in groups], _last_lr=[g["lr"] for g in groups])
    saved["hyper_parameters"].update(max_epochs=target, warmup_epochs=0,
        learning_rate=rates["frequency_shared"], new_module_learning_rate=rates["new_modules"],
        cart_backbone_learning_rate=rates["main_backbone"])
    transition = dict(completed_epochs=completed, global_step=saved["global_step"],
        previous_group_lrs=previous, target_group_lrs=rates,
        additional_epochs=additional_epochs, total_epochs=target,
        lr_policy="constant_adaptation")
    saved["fre_replace_v2_adaptation"] = transition
    return transition


def validate_adapted_checkpoint(saved, cfg):
    if saved.get("fre_replace_v2_adaptation") != cfg["transition"]:
        raise RuntimeError("Checkpoint belongs to a different adaptation phase")
    rates = cfg["transition"]["target_group_lrs"]
    groups = saved["optimizer_states"][0]["param_groups"]
    if (tuple(g.get("name") for g in groups) != GROUPS or
            any(g["lr"] != rates[g["name"]] for g in groups) or
            saved["lr_schedulers"][0]["base_lrs"] != [g["lr"] for g in groups]):
        raise RuntimeError("Fixed adaptation learning rates changed")


def record_report(cfg, epoch, stats, task_names):
    path = Path(cfg["report_path"])
    history = json.loads(path.read_text()) if path.exists() else []
    tasks = {task_names[k]: dict(psnr=v["psnr"] / v["count"], ssim=v["ssim"] / v["count"],
        delta_psnr=(v["psnr"] - v["base_psnr"]) / v["count"])
        for k, v in stats.items() if v["count"]}
    if not tasks or any(not math.isfinite(n) for t in tasks.values() for n in t.values()):
        raise RuntimeError("Empty/nonfinite adaptation validation results")
    history = [r for r in history if r["epoch"] < epoch]
    history.append(dict(epoch=epoch, tasks=tasks))
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    start = cfg["transition"]["completed_epochs"]
    if (epoch - start) % 5:
        return
    recent = history[-5:]
    report = dict(epoch=epoch, group_lrs=cfg["transition"]["target_group_lrs"],
                  recent5_mean_delta={t: sum(r["tasks"][t]["delta_psnr"] for r in recent) / len(recent)
                      for t in tasks})
    if len(history) >= 10:
        previous = history[-10:-5]
        report["change_from_previous5"] = {t: report["recent5_mean_delta"][t] -
            sum(r["tasks"][t]["delta_psnr"] for r in previous) / 5 for t in tasks}
    print("Adaptation 5-epoch report (fixed crop validation; no automatic LR change/stop): " +
          json.dumps(report, allow_nan=False), flush=True)


def command(cfg, path, resume=False):
    argv = build_command(cfg, path, resume=resume)
    argv[argv.index("-m") + 1] = "experiments.local_band_transfer_v2.adaptation_train"
    return argv


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", default="fre-replace-v2-b8-cache-total50-proposal-50-seed20261201")
    p.add_argument("--tag", default="fre-replace-v2-adapt-last-uniform5e6-v1")
    p.add_argument("--source", choices=("last", "best"), default="last",
                   help="Default: continue last.ckpt, NOT the historical macro-best")
    p.add_argument("--additional-epochs", type=int, default=20)
    p.add_argument("--backbone-lr", type=float, default=5e-6)
    p.add_argument("--frequency-lr", type=float, default=5e-6)
    p.add_argument("--new-module-lr", type=float, default=5e-6)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def execute(args):
    for name in (args.source_run, args.tag):
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Use safe, single-directory run/tag names")
    directory = ROOT / "experiment_results/fre_replace_v2" / args.tag
    path = directory / "continuation.json"
    out = ROOT / "experiment_checkpoints" / args.tag
    rates = dict(frequency_shared=args.frequency_lr, new_modules=args.new_module_lr,
                 main_backbone=args.backbone_lr)
    if path.exists():
        cfg = json.loads(path.read_text())
        if (cfg["source_run"] != args.source_run or cfg.get("source_selection", "best") != args.source or
                cfg["transition"]["additional_epochs"] != args.additional_epochs or
                cfg["transition"]["target_group_lrs"] != rates):
            raise RuntimeError("Prepared adaptation recipe differs; use a new tag")
        # Resume the pinned phase, even if source last/best has changed since.
        if not args.resume and (out / "last.ckpt").exists():
            raise RuntimeError("Adaptation already started; use --resume")
    else:
        if args.resume:
            raise RuntimeError("No prepared adaptation exists")
        for target in (directory, out, ROOT / "experiment_logs" / args.tag):
            if target.exists() and any(target.iterdir()):
                raise RuntimeError(f"Refusing nonempty output: {target}")
        source_record = ROOT / "experiment_results/fre_replace_v2" / args.source_run / "continuation.json"
        source_cfg = json.loads(source_record.read_text())
        if (source_cfg.get("version") != 2 or source_cfg["batch_size"] != 8 or source_cfg["accumulate"] != 1 or
                source_cfg["source_recipe"]["backbone_scope"] != "decoder_latent"):
            raise RuntimeError("Expected the existing V2 batch8/cache decoder+latent source")
        for name, expected in source_cfg["continuation_code_sha256"].items():
            if file_hash(Path(__file__).parent / name) != expected:
                raise RuntimeError(f"Source continuation code changed: {name}")
        source_dir = Path(source_cfg["checkpoint_directory"])
        source, best = select_source(source_dir, args.source)
        saved, source_digest = load_snapshot(source)
        if saved["hyper_parameters"]["model_variant"] != source_cfg["model_variant"]:
            raise RuntimeError("Source model mismatch")
        transition = migrate(saved, source_cfg, rates, args.additional_epochs)
        old = copy.deepcopy(source_cfg["source_recipe"])
        old.update(lr=args.frequency_lr, backbone_lr=args.backbone_lr, new_module_lr=args.new_module_lr)
        cfg = dict(version=3, source_run=args.source_run, source_selection=args.source, run_name=args.tag,
            model_variant=source_cfg["model_variant"], source_recipe=old,
            source_checkpoint=str(source), source_checkpoint_sha256=source_digest,
            source_best=str(best), source_best_sha256=file_hash(best),
            source_record_sha256=file_hash(source_record), transition=transition,
            schedule="constant_adaptation", epochs=transition["total_epochs"], batch_size=8, accumulate=1,
            checkpoint_directory=str(out), prepared_checkpoint=str(directory / "prepared-resume.ckpt"),
            report_path=str(directory / "adaptation-history.json"),
            continuation_code_sha256={n: file_hash(Path(__file__).parent / n) for n in FILES},
            reference_cache=copy.deepcopy(source_cfg["reference_cache"]))
    for name, expected in cfg["source_recipe"]["code_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise RuntimeError(f"Original implementation changed: {name}")
    for name, expected in cfg["source_recipe"]["lists_sha256"].items():
        if file_hash(Path(cfg["source_recipe"]["lists_root"]) / name) != expected:
            raise RuntimeError(f"Training lists changed: {name}")
    for name, expected in cfg["continuation_code_sha256"].items():
        if file_hash(Path(__file__).parent / name) != expected:
            raise RuntimeError(f"Adaptation code changed: {name}")
    if args.resume:
        validate_adapted_checkpoint(torch_load(out / "last.ckpt"), cfg)
    argv = command(cfg, path, args.resume)
    print(json.dumps(cfg["transition"], indent=2), flush=True)
    print("Source: " + cfg["source_checkpoint"], flush=True)
    print(f"Resume epoch {cfg['transition']['completed_epochs'] + 1}; "
          f"{cfg['transition']['additional_epochs']} additional epochs, total ceiling {cfg['epochs']}.", flush=True)
    print("Separate run; decoder+latent+frequency remain trainable; constant group LRs; "
          "batch8, patch192, 384 updates/epoch, L1, same holdout. No process will be stopped.", flush=True)
    print(shlex.join(argv), flush=True)
    if args.dry_run:
        return
    with (ROOT / ".fre_replace_v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_gpu_idle()
        if not path.exists():
            # Pin the source last/best and preserve the historical BEST separately.
            saved, digest = load_snapshot(cfg["source_checkpoint"])
            if digest != cfg["source_checkpoint_sha256"]:
                raise RuntimeError("Source checkpoint changed while preparing")
            source_dir = Path(cfg["source_checkpoint"]).parent
            historical, best_digest = load_snapshot(cfg["source_best"])
            if best_digest != cfg["source_best_sha256"]:
                raise RuntimeError("Historical macro-best changed while preparing")
            source_record = ROOT / "experiment_results/fre_replace_v2" / args.source_run / "continuation.json"
            if file_hash(source_record) != cfg["source_record_sha256"]:
                raise RuntimeError("Source recipe changed while preparing")
            source_cfg = json.loads(source_record.read_text())
            if migrate(saved, source_cfg, rates, args.additional_epochs) != cfg["transition"]:
                raise RuntimeError("Source transition changed while preparing")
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
