"""One serial, resumable command for six controlled arms, audits and PNG tests."""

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

import yaml

from .runtime import VARIANTS, setup
from .objective import STAGE_WEIGHT, CORRECTION_WEIGHT
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

SEED = 20261013
DEFAULT_TAG = "restoration-state-v1-memfix"
MICRO_BATCH = 1
ACCUMULATION = 8
VALIDATION_BATCH = 1
NUM_WORKERS = 2
PAIRS = [("baseline", "official"), ("rgb", "baseline"), ("band", "rgb"),
         ("demand", "band"), ("demand", "no_feedback"), ("demand", "no_aux"),
         ("demand", "baseline"), ("demand", "official")]


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--tag", default=DEFAULT_TAG)
    result.add_argument("--epochs", type=int, default=15)
    result.add_argument("--phase", choices=("all", "train", "audit", "evaluate"), default="all")
    result.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    result.add_argument("--output-root", type=Path, default=Path("experiment_results/restoration_state"))
    result.add_argument("--audit-max-per-task", type=int, default=20)
    result.add_argument("--dry-run", action="store_true")
    return result


def expected_hparams(args, arm):
    return dict(model_variant=VARIANTS[arm], max_epochs=args.epochs,
                learning_rate=5e-6, new_module_learning_rate=1e-4,
                cart_backbone_learning_rate=2e-6, cart_backbone_scope="decoder_latent",
                cart_train_scope="frequency", sampling_strategy="uniform_restoration",
                warmup_epochs=2, warmup_start_lr=1e-6, cart_task_weight=0.,
                cart_balance_weight=0., validation_regression_penalty=2.)


def best_checkpoint(root, job):
    paths = list((root / "experiment_checkpoints" / job["run_name"]).glob("best-macro-*.ckpt"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one best-macro checkpoint: {job['run_name']}")
    return paths[0]


def status(root, args, job):
    directory = root / "experiment_checkpoints" / job["run_name"]
    logs = root / "experiment_logs" / job["run_name"]
    last, marker = directory / "last.ckpt", directory / "training_complete.json"
    if last.exists() or marker.exists():
        metadata = sorted(logs.glob("version_*/hparams.yaml"))
        if not metadata:
            raise RuntimeError(f"Missing metadata: {logs}")
        for path in metadata:
            actual = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            for key, expected in expected_hparams(args, job["arm"]).items():
                value = actual.get(key)
                try:
                    matches = (math.isclose(float(value), expected, rel_tol=1e-8, abs_tol=1e-12)
                               if isinstance(expected, (int, float)) else value == expected)
                except (TypeError, ValueError):
                    matches = False
                if not matches:
                    raise RuntimeError(f"Mismatch {path}: {key}={value!r}, expected {expected!r}")
            for key in ("init_backbone", "reference_backbone"):
                value = actual.get(key)
                if key == "init_backbone" and value in (None, "null"):
                    continue
                source = Path(*value) if isinstance(value, list) else Path(value or "MISSING")
                if (root / source).resolve() != (root / "ckpt/adair5d.ckpt").resolve():
                    raise RuntimeError(f"Invalid official checkpoint reference: {path}")
    if marker.exists():
        completion = json.loads(marker.read_text())
        if (completion.get("status") != "complete" or completion.get("completed_epochs") != args.epochs
                or completion.get("requested_epochs") != args.epochs
                or completion.get("global_step") != args.epochs * 384
                or completion.get("checkpoint_policy") != "compact" or not last.exists()):
            raise RuntimeError(f"Unexpected training budget/policy: {marker}")
        best_checkpoint(root, job)
        return "complete"
    if last.exists():
        return "resume"
    return "partial" if directory.exists() or logs.exists() else "new"


def choose_job(root, args, arm):
    for attempt in range(1000):
        suffix = f"-retry{attempt}" if attempt else ""
        job = dict(arm=arm, run_name=f"state-{args.tag}-{arm}-{args.epochs}-seed{SEED}{suffix}")
        if status(root, args, job) != "partial":
            return job
    raise RuntimeError("Too many interrupted first-epoch runs")


def training_command(root, args, job, resume=False):
    command = [sys.executable, "-m", "experiments.restoration_state.train",
               "--model-variant", VARIANTS[job["arm"]], "--run-name", job["run_name"],
               "--reference-backbone", "ckpt/adair5d.ckpt", "--seed", str(SEED),
               "--sampling-strategy", "uniform_restoration", "--epochs", str(args.epochs),
               "--warmup-epochs", "2", "--warmup-start-lr", "1e-6",
               "--lr", "5e-6", "--new-module-lr", "1e-4", "--cart-backbone-lr", "2e-6",
               "--cart-backbone-scope", "decoder_latent", "--cart-train-scope", "frequency",
               "--samples-per-epoch", "3072", "--batch-size", str(MICRO_BATCH),
               "--accumulate-grad-batches", str(ACCUMULATION), "--patch-size", "192",
               "--num-workers", str(NUM_WORKERS), "--precision", "16-mixed",
               "--cart-task-weight", "0", "--cart-balance-weight", "0",
               "--cart-num-experts", "4", "--cart-router-temperature", "1",
               "--cart-router-temperature-end", "1", "--cart-dense-epochs", "0",
               "--cart-router-noise-scale", "0", "--cart-noise-anneal-epochs", "0",
               "--validation-fraction", "0.10", "--validation-batch-size", str(VALIDATION_BATCH),
               "--validation-regression-penalty", "2", "--check-val-every-n-epoch", "1",
               "--checkpoint-policy", "compact"]
    return command + (["--resume", str(root / "experiment_checkpoints" / job["run_name"] / "last.ckpt")]
                      if resume else ["--init-backbone", "ckpt/adair5d.ckpt"])


def configuration(root, args):
    from evaluate_experiment import build_parser
    from utils.evaluation_progress import evaluation_protocol
    protocol_args = build_parser().parse_args([
        "--ckpt", str(root / "ckpt/adair5d.ckpt"), "--data-root", str(args.data_root),
        "--tasks", "enhance", "denoise", "derain", "dehaze", "deblur", "--save-images",
        "--tile-size", "256", "--tile-overlap", "32", "--tile-tasks", "deblur"])
    sources = [*sorted((root / "experiments/restoration_state").glob("*.py")),
               root / "scripts/run_restoration_state_study.sh", root / "train_experiment.py",
               root / "scripts/run_frequency_validation_suite.py",
               *sorted((root / "net").glob("*.py")), *sorted((root / "utils").glob("*.py"))]
    lists = sorted((root / "data_reduced/lists").rglob("*.txt"))
    return dict(version=2, tag=args.tag, epochs=args.epochs, seed=SEED,
                arms=list(VARIANTS), scope="decoder_latent", samples_per_epoch=3072,
                patch_size=192, batch_size=MICRO_BATCH, accumulation=ACCUMULATION,
                validation_batch_size=VALIDATION_BATCH, num_workers=NUM_WORKERS,
                precision="16-mixed", float32_matmul_precision="high", validation_fraction=.1,
                stage_weight=STAGE_WEIGHT, correction_weight=CORRECTION_WEIGHT,
                new_lr=1e-4, checkpoint_policy="compact", audit_max_per_task=args.audit_max_per_task,
                test_protocol=evaluation_protocol(protocol_args, "original_exact"),
                source_sha256=protocol_digest([(str(p.relative_to(root)), file_digest(p)) for p in sources]),
                lists_sha256=protocol_digest([(str(p.relative_to(root)), file_digest(p)) for p in lists]))


def reports(root, output, jobs, models):
    from evaluate_experiment import write_csv
    from scripts.run_frequency_validation_suite import DATASETS, expanded_metrics
    validation, raw, comparisons, metrics = [], [], [], {}
    for job in jobs:
        rows = []
        for path in sorted((root / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv")):
            with path.open(newline="") as handle:
                rows.extend(row for row in csv.DictReader(handle) if row.get("val_score"))
        if rows:
            row = max(rows, key=lambda r: float(r["val_score"]))
            validation.append(dict(arm=job["arm"], epoch=row["epoch"], val_score=row["val_score"],
                                   val_macro_delta_psnr=row["val_macro_delta_psnr"]))
    for model in models:
        records = {}
        for dataset in DATASETS:
            directory = output / "evaluations" / model["variant"] / f"{model['id']}--{dataset[0]}"
            if not (directory / "evaluation_complete.json").exists():
                continue
            with (directory / "summary_metrics.csv").open(newline="") as handle:
                row = next(r for r in csv.DictReader(handle) if r["dataset"] == dataset[0])
            records[dataset[0]] = (float(row["psnr"]), float(row["ssim"]))
            raw.append(dict(model=model["id"], dataset=dataset[0], num_images=row["num_images"],
                            psnr=row["psnr"], ssim=row["ssim"]))
        metrics[model["id"]] = expanded_metrics(records)
        if len(records) == len(DATASETS):
            metrics[model["id"]]["seven_condition_macro"] = tuple(
                sum(value[i] for value in records.values()) / len(DATASETS) for i in (0, 1))
        for name, values in metrics[model["id"]].items():
            if name not in records:
                raw.append(dict(model=model["id"], dataset=name, num_images="", psnr=values[0], ssim=values[1]))
    for left, right in PAIRS:
        for name in sorted(metrics.get(left, {}).keys() & metrics.get(right, {}).keys()):
            a, b = metrics[left][name], metrics[right][name]
            comparisons.append(dict(comparison=f"{left}_minus_{right}", dataset=name,
                                    psnr_delta=a[0]-b[0], ssim_delta=a[1]-b[1]))
    write_csv(output / "validation_summary.csv", validation, ["arm", "epoch", "val_score", "val_macro_delta_psnr"])
    write_csv(output / "test_metrics.csv", raw, ["model", "dataset", "num_images", "psnr", "ssim"])
    write_csv(output / "comparisons.csv", comparisons, ["comparison", "dataset", "psnr_delta", "ssim_delta"])


def run(root, args):
    from scripts.run_frequency_validation_suite import DATASETS, evaluation_arguments, evaluation_ready
    output = args.output_root.resolve() / args.tag
    manifest_path = output / "suite_manifest.json"
    config = configuration(root, args)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["configuration"] != config:
            raise RuntimeError("Code/data/budget changed; preserve the run and choose a new --tag")
        jobs = manifest["jobs"]
        if [job["arm"] for job in jobs] != list(VARIANTS):
            raise RuntimeError("Invalid saved experiment grid")
    else:
        jobs = [choose_job(root, args, arm) for arm in VARIANTS]
    for job in jobs:
        if status(root, args, job) == "partial":
            job.update(choose_job(root, args, job["arm"]))
        state = status(root, args, job)
        print(f"TRAIN {job['arm']}: {state} -> {job['run_name']}", flush=True)
        if args.dry_run and state != "complete":
            print(shlex.join(training_command(root, args, job, state == "resume")))
    if args.phase in {"audit", "evaluate"} and any(status(root, args, job) != "complete" for job in jobs):
        raise RuntimeError("This phase requires all six completed training runs")
    if args.dry_run:
        print(f"6 arms x {args.epochs} epochs; same Decoder+Latent/frequency scope; five progressive arms share image supervision.")
        print(f"Memory profile: microbatch={MICRO_BATCH}, accumulate={ACCUMULATION}, effective batch=8; 384 updates/epoch; validation batch={VALIDATION_BATCH}.")
        print("Audits: five progressive models, 20 crops/condition by default, normal/zero/shift feedback.")
        print("Full tests + PNG: official + six models; LOL/noise/rain/haze/blur; GoPro tiles256/32.")
        print(f"Output: {output}. Dry run wrote nothing and started no jobs.")
        return
    from evaluate_experiment import image_paths, find_target
    for _, task, folder, _ in DATASETS:
        paths = image_paths(args.data_root / folder)
        if not paths:
            raise RuntimeError(f"Empty test dataset: {folder}")
        if task != "denoise":
            for path in paths:
                find_target(task, path, (args.data_root / folder).parent / "target")
    atomic_json(manifest_path, dict(configuration=config, jobs=jobs))
    models = [dict(id="official", variant="original_exact", checkpoint=root / "ckpt/adair5d.ckpt")]
    for job in jobs:
        state = status(root, args, job)
        if state != "complete":
            command = training_command(root, args, job, state == "resume")
            print("RUN " + shlex.join(command), flush=True)
            subprocess.run(command, cwd=root, check=True)
        if status(root, args, job) != "complete":
            raise RuntimeError(f"Training did not complete: {job['run_name']}")
        models.append(dict(id=job["arm"], variant=VARIANTS[job["arm"]], checkpoint=best_checkpoint(root, job)))
        reports(root, output, jobs, models)
    if args.phase == "train":
        return
    if args.phase in {"all", "audit"}:
        for model in models[2:]:
            command = [sys.executable, "-m", "experiments.restoration_state.audit",
                       "--ckpt", str(model["checkpoint"]), "--output", str(output / "audits" / model["id"]),
                       "--max-per-task", str(args.audit_max_per_task)]
            print("AUDIT " + shlex.join(command), flush=True)
            subprocess.run(command, cwd=root, check=True)
    if args.phase == "audit":
        return
    for dataset in DATASETS:
        for model in models:
            parsed, previous = evaluation_arguments(root, output, model, dataset, args.data_root)
            if not evaluation_ready(parsed, model["variant"], dataset):
                command = [sys.executable, "-m", "experiments.restoration_state.evaluate", *previous[2:]]
                print("EVAL " + shlex.join(command), flush=True)
                subprocess.run(command, cwd=root, check=True)
                if not evaluation_ready(parsed, model["variant"], dataset):
                    raise RuntimeError("Incomplete evaluation")
            reports(root, output, jobs, models)
    atomic_json(output / "evaluation_complete.json", dict(status="complete", models=7, datasets=len(DATASETS)))
    if args.phase == "all":
        atomic_json(output / "suite_complete.json", dict(status="complete", models=7, datasets=len(DATASETS)))


def reject_active_jobs():
    scripts = {"train_experiment.py", "evaluate_experiment.py", "run_all_frequency_experiments.sh"}
    modules = {"scripts.run_frequency_validation_suite", "experiments.hog_module_study.run",
               "experiments.hog_module_study.train", "experiments.hog_module_study.evaluate",
               "experiments.restoration_state.run", "experiments.restoration_state.train",
               "experiments.restoration_state.evaluate", "experiments.restoration_state.audit"}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or path.name == str(os.getpid()):
            continue
        try:
            tokens = (path / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(token in modules or Path(token).name in scripts for token in tokens if token):
            raise RuntimeError(f"Training/evaluation already active (PID {path.name}); run this queue after it finishes")


def main():
    args = parser().parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) or args.epochs <= 2 or args.audit_max_per_task < 0:
        raise ValueError("Use a safe tag, epochs > 2, and nonnegative audit budget")
    if os.environ.get("CART_SEED", str(SEED)) != str(SEED):
        raise ValueError(f"Keep CART_SEED={SEED} for the common held-out scenes")
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    setup()
    if args.dry_run:
        run(root, args)
        return
    reject_active_jobs()
    lock = root / "experiment_results/.frequency_validation_suite.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another experiment queue holds the workspace lock") from exc
        run(root, args)


if __name__ == "__main__":
    main()
