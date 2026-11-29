"""Offline feature-AFLB study; does not launch training during code checks.

One command runs all matched budgets serially, then saves PNGs and per-task
paired metrics. Default fre3 only; --scales all is a separate architecture/tag.
Arms: fixed-soft AdaIR control, identity removal, equal-shape pixel packing
+conv, Haar+conv, independent attention/KBA, cross-conditioned attention/KBA.
No RGB heads, experts, gradient descriptors, product terms or auxiliary losses.
"""

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from types import SimpleNamespace

import yaml

from experiments.official_msfn import run as existing
from experiments.official_msfn.train import lr_factor
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .model import ARMS, SCOPES
from .runtime import VARIANTS, setup

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261013


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--tag", default="aflb-wavelet-v1-fre3-b2")
    result.add_argument("--scales", choices=SCOPES, default="fre3")
    result.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    result.add_argument("--phase", choices=("all", "train", "audit", "evaluate", "report"), default="all")
    result.add_argument("--audit-max-per-task", type=int, default=20,
                        help="Joint-model held-out intervention audit; 0 disables it")
    result.add_argument("--epochs", type=int, default=15)
    result.add_argument("--batch-size", type=int, choices=(1, 2), default=2)
    result.add_argument("--lr", type=float, default=1e-6, help="Pretrained frequency modules")
    result.add_argument("--backbone-lr", type=float, default=5e-7)
    result.add_argument("--replacement-lr", type=float, default=5e-5)
    result.add_argument("--sampling-strategy", choices=("original_profile", "uniform_restoration"), default="original_profile")
    result.add_argument("--warmup-updates", type=int, default=384)
    result.add_argument("--lr-start-factor", type=float, default=.1)
    result.add_argument("--lr-min-factor", type=float, default=.1)
    result.add_argument("--init-official", type=Path, default=Path("ckpt/adair5d.ckpt"))
    result.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    result.add_argument("--gopro-root", type=Path, default=existing.common.OLD_TEST / "sample_data")
    result.add_argument("--gopro-manifest", type=Path, default=existing.common.OLD_TEST / "gopro_sample_manifest.json")
    result.add_argument("--output-root", type=Path, default=Path("experiment_results/aflb_wavelet"))
    result.add_argument("--tasks", nargs="+", choices=("enhance", "denoise", "derain", "dehaze", "deblur"),
                        default=["enhance", "denoise", "derain", "dehaze", "deblur"])
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--reuse-control-from", type=Path,
                        help="Verified completed official_msfn suite; reuse its native control, never convert weights")
    result.add_argument("--prepare-only", action="store_true",
                        help="Persist the verified queue and reports without starting training or evaluation")
    return result


def variant(args, job):
    if job.get("reused_control"):
        return existing.VARIANTS["control"]
    return VARIANTS[args.scales, job["arm"]]


def train_command(args, job, resume=False):
    if job.get("reused_control"):
        raise RuntimeError("A reused completed control must never be retrained")
    # Reuse the established recipe construction, not its models or files.
    proxy = dict(job, arm="control")
    command = existing.train_command(args, proxy, resume)
    command[2] = "experiments.aflb_wavelet.train"
    command[command.index("--model-variant") + 1] = variant(args, job)
    return command


def best_checkpoint(job):
    paths = list((ROOT / "experiment_checkpoints" / job["run_name"]).glob("best-macro-*.ckpt"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one trained diagnostic best: {job['run_name']}")
    return paths[0]


def training_status(args, job):
    if job.get("reused_control"):
        if job["arm"] != "control":
            raise RuntimeError("Only the identical control may be reused")
        for path, digest in job["reused_control"]["file_sha256"].items():
            if not Path(path).is_file() or file_digest(path) != digest:
                raise RuntimeError(f"Reused control evidence changed: {path}")
        if existing.training_status(args, job) != "complete":
            raise RuntimeError("Reused control is no longer complete")
        return "complete"
    directory = ROOT / "experiment_checkpoints" / job["run_name"]
    last, complete = directory / "last.ckpt", directory / "training_complete.json"
    if last.exists() or complete.exists():
        paths = sorted((ROOT / "experiment_logs" / job["run_name"]).glob("version_*/hparams.yaml"))
        if not paths:
            raise RuntimeError("Missing training metadata")
        expected = dict(model_variant=variant(args, job), aflb_wavelet_version=1,
            aflb_scope=args.scales, aflb_arm=job["arm"], loss="final_L1_only", max_epochs=args.epochs,
            learning_rate=args.lr, new_module_learning_rate=args.replacement_lr,
            cart_backbone_learning_rate=args.backbone_lr, cart_backbone_scope="decoder_latent",
            cart_train_scope="frequency", sampling_strategy=args.sampling_strategy,
            updates_per_epoch=384, warmup_updates=args.warmup_updates,
            lr_start_factor=args.lr_start_factor, lr_min_factor=args.lr_min_factor,
            data_stream_version=1, lr_schedule="groupwise_step_warmup_cosine")
        for path in paths:
            actual = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            for key, value in expected.items():
                try:
                    valid = (math.isclose(float(actual.get(key)), value, rel_tol=1e-8, abs_tol=1e-12)
                             if isinstance(value, (int, float)) else actual.get(key) == value)
                except (ValueError, TypeError):
                    valid = False
                if not valid:
                    raise RuntimeError(f"Training recipe changed: {path}, {key}={actual.get(key)}")
            for key in ("init_backbone", "reference_backbone"):
                recorded = actual.get(key)
                if key == "init_backbone" and recorded in (None, "null"):
                    continue
                source = Path(*recorded) if isinstance(recorded, list) else Path(recorded or "MISSING")
                if (ROOT / source).resolve() != args.init_official.resolve():
                    raise RuntimeError(f"Official source changed: {path}")
    if complete.exists():
        item = json.loads(complete.read_text())
        if (not last.exists() or item.get("status") != "complete"
                or item.get("completed_epochs") != args.epochs or item.get("requested_epochs") != args.epochs
                or item.get("global_step") != args.epochs * 384 or item.get("checkpoint_policy") != "compact"):
            raise RuntimeError(f"Invalid completion record: {complete}")
        best_checkpoint(job)
        return "complete"
    if last.exists():
        return "resume"
    return "partial" if directory.exists() or (ROOT / "experiment_logs" / job["run_name"]).exists() else "new"


def choose_job(args, arm):
    for attempt in range(1000):
        suffix = f"-retry{attempt}" if attempt else ""
        job = dict(arm=arm, run_name=f"wavelet-{args.tag}-{args.scales}-{arm}-{args.epochs}-seed{SEED}{suffix}")
        if training_status(args, job) != "partial":
            return job
    raise RuntimeError("Too many interrupted first-epoch runs")


def reused_control(args, haze, previous):
    """Require exact legacy recipe/data/source fingerprints, not similar PSNR."""
    source = args.reuse_control_from.resolve() / "suite_manifest.json"
    saved = json.loads(source.read_text())
    proxy = SimpleNamespace(**{**vars(args), "arms": saved["configuration"]["arms"]})
    if existing.configuration(proxy, haze) != saved["configuration"]:
        raise RuntimeError("Cannot reuse control: legacy source/data/training/evaluation protocol changed")
    matches = [j for j in saved["jobs"] if j["arm"] == "control"]
    if len(matches) != 1 or existing.training_status(args, matches[0]) != "complete":
        raise RuntimeError("Source must contain one completed, same-budget control")
    job = dict(matches[0])
    checkpoints = ROOT / "experiment_checkpoints" / job["run_name"]
    evidence = [source, existing.best_checkpoint(job), checkpoints / "last.ckpt",
                checkpoints / "training_complete.json"]
    logs = ROOT / "experiment_logs" / job["run_name"]
    evidence += sorted(logs.glob("version_*/hparams.yaml")) + sorted(logs.glob("version_*/metrics.csv"))
    job["reused_control"] = dict(
        source_suite=str(source.parent), native_variant=existing.VARIANTS["control"],
        reason="Identical fixed-soft0.12 architecture, recipe, data and completed budget; no test-based selection",
        interrupted_duplicate=previous["run_name"] if previous else None,
        file_sha256={str(p.resolve()): file_digest(p) for p in evidence})
    return job


def validation_best(job):
    rows = []
    for path in sorted((ROOT / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv")):
        with path.open(newline="") as handle:
            rows.extend(r for r in csv.DictReader(handle) if r.get("val_score"))
    if any(not math.isfinite(float(r["val_score"])) for r in rows):
        raise RuntimeError("Nonfinite validation score")
    return max(rows, key=lambda r: float(r["val_score"])) if rows else None


def selection(args, job):
    best = validation_best(job)
    chosen = dict(model="official", variant="original_exact", checkpoint=str(args.init_official), score=0.)
    if best and float(best["val_score"]) > 0 and float(best["val_haze_feasible"]) == 1:
        chosen = dict(model=job["arm"], variant=variant(args, job), checkpoint=str(best_checkpoint(job)),
                      score=float(best["val_score"]), epoch=int(float(best["epoch"])))
    return dict(arm=job["arm"], selected=chosen, trained_best_score=float(best["val_score"]) if best else None,
                rule="Official score0 is a candidate; validation only, never test selection")


def reports(args, output, jobs, records):
    validation = []
    for job in jobs:
        best = validation_best(job)
        if best:
            validation.append(dict(arm=job["arm"], **{k: best.get(k, "") for k in
                ("epoch", "val_score", "val_delta_psnr_denoise", "val_delta_psnr_derain", "val_delta_psnr_dehaze")}))
    existing.common.write_csv_atomic(output / "validation_summary.csv", validation,
        ["arm", "epoch", "val_score", "val_delta_psnr_denoise", "val_delta_psnr_derain", "val_delta_psnr_dehaze"])
    atomic_json(output / "selection.json", dict(initial_official_score=0,
        choices=[selection(args, job) for job in jobs],
        note="Trained diagnostic checkpoints are evaluated even if official remains selected; a positive score alone does not establish simultaneous task gains."))
    if records is None:
        return
    metrics, comparisons = [], []
    for model, datasets in records.items():
        for dataset, rows in datasets.items():
            metrics.append(dict(model=model, dataset=dataset, num_images=len(rows),
                                psnr=sum(float(r["psnr"]) for r in rows) / len(rows),
                                ssim=sum(float(r["ssim"]) for r in rows) / len(rows)))
    pairs = [(arm, "official") for arm in args.arms]
    pairs += [(arm, "control") for arm in args.arms if arm != "control"]
    pairs += [("wavelet_conv", "packed_conv"), ("independent", "wavelet_conv"), ("joint", "independent")]
    for left, right in pairs:
        for dataset in sorted(records.get(left, {}).keys() & records.get(right, {}).keys()):
            comparisons.append(dict(comparison=f"{left}_minus_{right}", dataset=dataset,
                **existing.paired_metrics(records[left][dataset], records[right][dataset])))
    existing.common.write_csv_atomic(output / "test_metrics.csv", metrics,
                                    ["model", "dataset", "num_images", "psnr", "ssim"])
    existing.common.write_csv_atomic(output / "comparisons.csv", comparisons,
        ["comparison", "dataset", "num_images", "num_scenes", "psnr_delta", "ssim_delta", "wins", "losses",
         "ci95_low", "ci95_high"])


def configuration(args, haze):
    # Include the EXACT reused helpers, not every experiment directory. No
    # edits to legacy files are needed for this isolated package to function.
    paths = [*sorted(Path(__file__).parent.glob("*.py")),
        *sorted((ROOT / "experiments/official_msfn").glob("*.py")),
        ROOT / "experiments/rgb_kba/run.py", *sorted((ROOT / "net").glob("*.py")),
        *sorted((ROOT / "utils").glob("*.py")), ROOT / "train_experiment.py", ROOT / "evaluate_experiment.py",
        ROOT / "scripts/run_aflb_wavelet_study.sh"]
    lists = sorted((ROOT / "data_reduced/lists").glob("*/*.txt"))
    if not lists:
        raise RuntimeError("Missing training lists")
    return dict(version=1, scopes=args.scales, arms=args.arms, tasks=args.tasks, epochs=args.epochs,
        seed=SEED, audit_max_per_task=args.audit_max_per_task,
        samples_per_epoch=3072, patch_size=192, batch_size=args.batch_size,
        accumulation=8 // args.batch_size, updates_per_epoch=384,
        init_official=str(args.init_official), checkpoint_sha256=file_digest(args.init_official),
        data_root=str(args.data_root), gopro_root=str(args.gopro_root),
        gopro_manifest_sha256=file_digest(args.gopro_manifest) if "deblur" in args.tasks else None,
        haze_sample=haze, sampling_strategy=args.sampling_strategy, lr=args.lr, backbone_lr=args.backbone_lr,
        replacement_lr=args.replacement_lr, warmup_updates=args.warmup_updates,
        lr_start_factor=args.lr_start_factor, lr_min_factor=args.lr_min_factor,
        loss="final_L1_only", precision="16-mixed", data_stream_version=1,
        source_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in paths]),
        lists_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in lists]))


def run(args):
    setup()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) or args.epochs <= 2:
        raise ValueError("Use a simple tag and at least three epochs")
    if len(set(args.arms)) != len(args.arms) or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Duplicate arm/task")
    if args.audit_max_per_task < 0:
        raise ValueError("Audit sample count must be nonnegative")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.backbone_lr, args.replacement_lr)):
        raise ValueError("LRs must be finite and positive")
    lr_factor(0, 384 * args.epochs, args.warmup_updates, args.lr_start_factor, args.lr_min_factor)
    for name in ("init_official", "data_root", "gopro_root", "gopro_manifest", "output_root"):
        setattr(args, name, getattr(args, name).resolve())
    if not args.init_official.is_file():
        raise FileNotFoundError(args.init_official)
    if "deblur" in args.tasks:
        existing.common.validate_gopro(args)
    output = args.output_root / args.tag
    haze = existing.haze_sample(args) if "dehaze" in args.tasks else None
    config = configuration(args, haze)
    manifest = output / "suite_manifest.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    jobs = saved["jobs"] if saved else [choose_job(args, arm) for arm in args.arms]
    migrate = False
    if args.reuse_control_from:
        if "control" not in args.arms:
            raise ValueError("Include control when reusing it")
        previous = next((j for j in jobs if j["arm"] == "control"), None)
        imported = reused_control(args, haze, previous)
        if previous and previous.get("reused_control"):
            imported["reused_control"]["interrupted_duplicate"] = previous["reused_control"]["interrupted_duplicate"]
        jobs = [imported if j["arm"] == "control" else j for j in jobs]
        if saved and saved["configuration"] != config:
            changed = {k for k in saved["configuration"].keys() | config.keys()
                       if saved["configuration"].get(k) != config.get(k)}
            if changed != {"source_sha256"}:
                raise RuntimeError(f"Reuse cannot change experiment recipe/data: {sorted(changed)}")
            if any((ROOT / folder / j["run_name"]).exists() for j in saved["jobs"]
                   if j["arm"] != "control" for folder in ("experiment_logs", "experiment_checkpoints")):
                raise RuntimeError("Cannot migrate source fingerprints after non-control training started")
            if (output / "evaluations").exists():
                raise RuntimeError("Cannot migrate a suite with existing evaluations; use a new tag")
            migrate = True
    if saved and saved["configuration"] != config and not migrate:
        raise RuntimeError("Study source/data/recipe changed; use a new --tag")
    if args.phase in {"all", "train"}:
        jobs = [choose_job(args, j["arm"]) if training_status(args, j) == "partial" else j for j in jobs]
    if args.dry_run:
        print(f"Output: {output}; phase={args.phase}; NO WRITES")
        print(f"Scope={args.scales}; {3072 // args.batch_size} batches/epoch; 384 updates; effective batch8")
        print("Official weights; L1 only; no RGB/experts/gradient conditions. New blocks start as identity, NOT pretrained AFLBs.")
        for job in jobs:
            state = training_status(args, job)
            print(f"[{job['arm']}] {state}" + (" (reused native official_msfn control)" if job.get("reused_control") else ""))
            if state != "complete" and args.phase in {"all", "train"}:
                print(shlex.join(train_command(args, job, state == "resume")))
        print("Tests: LOL15, BSD68x3, Rain100L100, fixed random100 SOTS/GoPro; PNG + incremental paired metrics.")
        print(f"Joint-model exploratory intervention audit: {args.audit_max_per_task} per task, not independent test.")
        return
    if args.phase != "report" and not args.prepare_only:
        existing.ensure_gpu_idle()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if migrate:
            backup = output / "suite_manifest.before_control_reuse.json"
            if backup.exists():
                raise RuntimeError("Migration backup already exists; inspect it before another migration")
            atomic_json(backup, saved)
        atomic_json(manifest, dict(configuration=config, jobs=jobs))
        if args.prepare_only:
            reports(args, output, jobs, None)
            print("Queue prepared. No training/evaluation started; completed control is reused.")
            return
        if args.phase in {"all", "train"}:
            for job in jobs:
                status = training_status(args, job)
                if status != "complete":
                    command = train_command(args, job, status == "resume")
                    existing.ensure_gpu_idle()
                    print(shlex.join(command), flush=True)
                    subprocess.run(command, cwd=ROOT, check=True)
                    if training_status(args, job) != "complete":
                        raise RuntimeError(f"Incomplete training: {job['arm']}")
                reports(args, output, jobs, None)
        if args.phase == "train":
            return
        if args.phase in {"all", "audit"} and args.audit_max_per_task:
            joint = next((j for j in jobs if j["arm"] == "joint"), None)
            if joint is None and args.phase == "audit":
                raise RuntimeError("Include the joint arm to audit it")
            if joint is not None:
                if training_status(args, joint) != "complete":
                    raise RuntimeError("Finish joint training before audit")
                existing.ensure_gpu_idle()
                command = [sys.executable, "-m", "experiments.aflb_wavelet.audit",
                    "--ckpt", str(best_checkpoint(joint)), "--output", str(output / "audits/joint"),
                    "--max-per-task", str(args.audit_max_per_task)]
                print(shlex.join(command), flush=True)
                subprocess.run(command, cwd=ROOT, check=True)
        if args.phase == "audit":
            return
        if haze is not None and args.phase != "report":
            existing.prepare_haze(output, haze)
        models = [dict(id="official", variant="original_exact", checkpoint=args.init_official)]
        for job in jobs:
            if training_status(args, job) == "complete":
                models.append(dict(id=job["arm"], variant=variant(args, job), checkpoint=best_checkpoint(job)))
            elif args.phase != "report":
                raise RuntimeError(f"Train {job['arm']} before evaluation")
        records = {m["id"]: {} for m in models}
        for dataset in existing.common.DATASETS:
            if dataset[1] not in args.tasks:
                continue
            if (args.phase == "report" and dataset[1] == "dehaze"
                    and not (output / "sample_data/dehaze/input").is_dir()):
                continue
            for model in models:
                parsed, command, _ = existing.evaluation_args(args, model, dataset, output)
                command[2] = "experiments.aflb_wavelet.evaluate"
                folder = parsed.output_root / model["variant"] / parsed.result_name
                rows = existing.common.read_piece(folder, parsed, dataset)
                if rows is None and args.phase != "report":
                    existing.ensure_gpu_idle()
                    print(shlex.join(command), flush=True)
                    try:
                        subprocess.run(command, cwd=ROOT, check=True)
                    finally:
                        reports(args, output, jobs, records)
                    rows = existing.common.read_piece(folder, parsed, dataset)
                    if rows is None:
                        raise RuntimeError(f"Incomplete evaluation: {folder}")
                if rows is not None:
                    records[model["id"]][dataset[0]] = rows
                    reports(args, output, jobs, records)
                    print(f"Updated: {model['id']} / {dataset[0]} ({len(rows)} images)", flush=True)
        reports(args, output, jobs, records)


def main():
    os.chdir(ROOT)
    run(parser().parse_args())


if __name__ == "__main__":
    main()
