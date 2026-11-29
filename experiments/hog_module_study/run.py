"""Serial, resumable four-arm operator study. --dry-run is strictly read-only."""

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

SEED = 20261013
SCOPE = "decoder_latent"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--tag", default="hog-replace-v1")
    result.add_argument("--epochs", type=int, default=15)
    result.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    result.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    result.add_argument("--output-root", type=Path, default=Path("experiment_results/hog_module_study"))
    result.add_argument("--dry-run", action="store_true")
    return result


def run_name(args, arm, attempt=0):
    retry = f"-retry{attempt}" if attempt else ""
    return f"hog-module-{args.tag}-{arm}-{args.epochs}-seed{SEED}{retry}"


def expected_hparams(args, arm):
    return dict(model_variant=VARIANTS[arm], max_epochs=args.epochs,
                learning_rate=5e-6, new_module_learning_rate=1e-5,
                cart_backbone_learning_rate=2e-6, cart_backbone_scope=SCOPE,
                cart_train_scope="frequency", sampling_strategy="uniform_restoration",
                warmup_epochs=2, warmup_start_lr=1e-6, cart_task_weight=0,
                cart_balance_weight=0, cart_num_experts=4, cart_dense_epochs=0,
                cart_router_noise_scale=0, cart_noise_anneal_epochs=0,
                validation_regression_penalty=2)


def status(root, args, job):
    checkpoint_dir = root / "experiment_checkpoints" / job["run_name"]
    logs = root / "experiment_logs" / job["run_name"]
    marker = checkpoint_dir / "training_complete.json"
    last = checkpoint_dir / "last.ckpt"
    if marker.is_file() or last.is_file():
        metadata = sorted(logs.glob("version_*/hparams.yaml"))
        if not metadata:
            raise RuntimeError(f"Cannot verify checkpoint without training metadata: {checkpoint_dir}")
        for path in metadata:
            actual = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            for key, expected in expected_hparams(args, job["arm"]).items():
                value = actual.get(key)
                if isinstance(expected, (int, float)):
                    try:
                        matches = math.isclose(float(value), expected, rel_tol=1e-8, abs_tol=1e-12)
                    except (TypeError, ValueError):
                        matches = False
                else:
                    matches = value == expected
                if not matches:
                    raise RuntimeError(f"Training configuration mismatch: {path}: {key}={value!r}")
            for key in ("init_backbone", "reference_backbone"):
                value = actual.get(key)
                if key == "init_backbone" and value in (None, "null"):
                    continue  # A resumed logger has --resume instead of --init-backbone.
                source = Path(*value) if isinstance(value, list) else Path(value or "MISSING")
                if (root / source).resolve() != (root / "ckpt/adair5d.ckpt").resolve():
                    raise RuntimeError(f"Unexpected official initialization/reference in {path}")
    if marker.is_file():
        data = json.loads(marker.read_text())
        if (data.get("status") != "complete" or data.get("completed_epochs") != args.epochs
                or data.get("requested_epochs") != args.epochs
                or data.get("global_step") != args.epochs * 384
                or data.get("checkpoint_policy") != "compact"):
            raise RuntimeError(f"Unexpected completed training budget/policy: {marker}")
        best_checkpoint(root, job)
        if not last.is_file():
            raise RuntimeError(f"Missing rolling checkpoint: {last}")
        return "complete"
    if last.is_file():
        return "resume"
    return "partial_without_checkpoint" if checkpoint_dir.exists() or logs.exists() else "new"


def choose_job(root, args, arm):
    for attempt in range(1000):
        job = dict(arm=arm, run_name=run_name(args, arm, attempt))
        if status(root, args, job) != "partial_without_checkpoint":
            return job
    raise RuntimeError("Too many interrupted first-epoch runs")


def best_checkpoint(root, job):
    directory = root / "experiment_checkpoints" / job["run_name"]
    paths = list(directory.glob("best-macro-*.ckpt"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected exactly one validation-selected checkpoint: {directory}")
    return paths[0]


def training_command(root, args, job, resume):
    command = [sys.executable, "-m", "experiments.hog_module_study.train",
               "--model-variant", VARIANTS[job["arm"]],
               "--reference-backbone", "ckpt/adair5d.ckpt", "--run-name", job["run_name"],
               "--seed", str(SEED), "--sampling-strategy", "uniform_restoration",
               "--epochs", str(args.epochs), "--warmup-epochs", "2", "--warmup-start-lr", "1e-6",
               "--lr", "5e-6", "--new-module-lr", "1e-5", "--cart-backbone-lr", "2e-6",
               "--cart-backbone-scope", SCOPE, "--cart-train-scope", "frequency",
               "--samples-per-epoch", "3072", "--batch-size", "2", "--accumulate-grad-batches", "4",
               "--patch-size", "192", "--cart-task-weight", "0", "--cart-balance-weight", "0",
               "--cart-num-experts", "4", "--cart-router-temperature", "1",
               "--cart-router-temperature-end", "1", "--cart-dense-epochs", "0",
               "--cart-router-noise-scale", "0", "--cart-noise-anneal-epochs", "0",
               "--validation-fraction", "0.10", "--validation-batch-size", "2",
               "--validation-regression-penalty", "2", "--check-val-every-n-epoch", "1",
               "--checkpoint-policy", "compact"]
    if resume:
        command += ["--resume", str(root / "experiment_checkpoints" / job["run_name"] / "last.ckpt")]
    else:
        command += ["--init-backbone", "ckpt/adair5d.ckpt"]
    return command


def configuration(root, args):
    from evaluate_experiment import build_parser
    from utils.evaluation_progress import evaluation_protocol, file_digest, protocol_digest
    protocol_args = build_parser().parse_args([
        "--ckpt", str(root / "ckpt/adair5d.ckpt"), "--data-root", str(args.data_root),
        "--tasks", "enhance", "denoise", "derain", "dehaze", "deblur", "--save-images",
        "--tile-size", "256", "--tile-overlap", "32", "--tile-tasks", "deblur"])
    sources = sorted((root / "experiments/hog_module_study").glob("*.py")) + [
        root / "experiments/hog_module_study/THIRD_PARTY_LICENSE.txt",
        root / "scripts/run_hog_module_study.sh", root / "train_experiment.py",
        root / "scripts/run_frequency_validation_suite.py", root / "utils/model_factory.py",
        *sorted((root / "net").glob("*.py")), *sorted((root / "utils").glob("*.py"))]
    lists = sorted((root / "data_reduced/lists").rglob("*.txt"))
    return dict(version=1, tag=args.tag, epochs=args.epochs, seed=SEED, scope=SCOPE,
                replaced_blocks=["decoder_level3.0", "decoder_level3.1"],
                initialization="official projections mapped; not function-equivalent",
                checkpoint_policy="compact", loss="L1", experts=False,
                test_protocol=evaluation_protocol(protocol_args, "original_exact"),
                source_sha256=protocol_digest([(str(p.relative_to(root)), file_digest(p)) for p in sources]),
                lists_sha256=protocol_digest([(str(p.relative_to(root)), file_digest(p)) for p in lists]))


def reports(root, output, jobs, models):
    from evaluate_experiment import write_csv
    from scripts.run_frequency_validation_suite import DATASETS, expanded_metrics
    raw, validation, comparisons, metrics = [], [], [], {}
    for job in jobs:
        values = []
        for path in sorted((root / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv")):
            with path.open(newline="") as handle:
                values.extend(row for row in csv.DictReader(handle) if row.get("val_score"))
        if values:
            best = max(values, key=lambda row: float(row["val_score"]))
            validation.append(dict(arm=job["arm"], run_name=job["run_name"], epoch=best["epoch"],
                                   val_score=best["val_score"], val_macro_delta_psnr=best["val_macro_delta_psnr"]))
    for model in models:
        records = {}
        for dataset in DATASETS:
            directory = output / "evaluations" / model["variant"] / f"{model['id']}--{dataset[0]}"
            if not (directory / "evaluation_complete.json").is_file():
                continue
            with (directory / "summary_metrics.csv").open(newline="") as handle:
                row = next(row for row in csv.DictReader(handle) if row["dataset"] == dataset[0])
            records[dataset[0]] = (float(row["psnr"]), float(row["ssim"]))
            raw.append(dict(model=model["id"], dataset=dataset[0], num_images=row["num_images"],
                            psnr=row["psnr"], ssim=row["ssim"]))
        metrics[model["id"]] = expanded_metrics(records)
        for name, values in metrics[model["id"]].items():
            if name not in records:
                raw.append(dict(model=model["id"], dataset=name, num_images="",
                                psnr=values[0], ssim=values[1]))
    pairs = [(arm, "official") for arm in VARIANTS] + [(arm, "baseline") for arm in ("attention", "diff", "both")]
    pairs += [("both", "attention"), ("both", "diff")]
    for left, right in pairs:
        for name in sorted(metrics.get(left, {}).keys() & metrics.get(right, {}).keys()):
            a, b = metrics[left][name], metrics[right][name]
            comparisons.append(dict(comparison=f"{left}_minus_{right}", dataset=name,
                                    psnr_delta=a[0] - b[0], ssim_delta=a[1] - b[1]))
    # Factorial interaction: whether combining operators adds beyond their individual effects.
    if all(arm in metrics for arm in VARIANTS):
        common = set.intersection(*(set(metrics[arm]) for arm in VARIANTS))
        for name in sorted(common):
            delta = [metrics["both"][name][i] - metrics["attention"][name][i]
                     - metrics["diff"][name][i] + metrics["baseline"][name][i] for i in (0, 1)]
            comparisons.append(dict(comparison="factorial_interaction", dataset=name,
                                    psnr_delta=delta[0], ssim_delta=delta[1]))
    write_csv(output / "validation_summary.csv", validation,
              ["arm", "run_name", "epoch", "val_score", "val_macro_delta_psnr"])
    write_csv(output / "test_metrics.csv", raw, ["model", "dataset", "num_images", "psnr", "ssim"])
    write_csv(output / "comparisons.csv", comparisons, ["comparison", "dataset", "psnr_delta", "ssim_delta"])


def run(root, args):
    from scripts.run_frequency_validation_suite import DATASETS, evaluation_arguments, evaluation_ready
    from utils.evaluation_progress import atomic_json
    output = args.output_root.resolve() / args.tag
    manifest_path = output / "suite_manifest.json"
    config = configuration(root, args)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["configuration"] != config:
            raise RuntimeError("Code/data/protocol/budget changed; preserve this run and choose a new --tag")
        jobs = manifest["jobs"]
        if [job["arm"] for job in jobs] != list(VARIANTS):
            raise RuntimeError("Invalid saved arm grid")
    else:
        jobs = [choose_job(root, args, arm) for arm in VARIANTS]
    for job in jobs:
        state = status(root, args, job)
        if state == "partial_without_checkpoint":
            job.update(choose_job(root, args, job["arm"]))
            state = status(root, args, job)
        print(f"TRAIN {job['arm']}: {state} -> {job['run_name']}", flush=True)
        if args.dry_run and state != "complete":
            print(shlex.join(training_command(root, args, job, state == "resume")), flush=True)
    if args.phase == "evaluate" and any(status(root, args, job) != "complete" for job in jobs):
        raise RuntimeError("Evaluation phase requires all four completed training runs")
    if args.dry_run:
        print(f"Phase={args.phase}; 4 arms; Decoder+Latent; 15 epochs by default; no experts/extra loss.")
        print(f"Full tests + PNGs: official + 4 models; LOL/noise15/25/50/rain/haze/blur; GoPro tiles256/32.")
        print(f"Output={output}; dry-run started nothing and wrote nothing.")
        return
    # Read-only validation of every target pair before any expensive training.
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
            raise RuntimeError(f"Training returned without verified completion: {job['run_name']}")
        models.append(dict(id=job["arm"], variant=VARIANTS[job["arm"]], checkpoint=best_checkpoint(root, job)))
        reports(root, output, jobs, models)
    if args.phase == "train":
        return
    for dataset in DATASETS:
        for model in models:
            parsed, original_command = evaluation_arguments(root, output, model, dataset, args.data_root)
            if not evaluation_ready(parsed, model["variant"], dataset):
                command = [sys.executable, "-m", "experiments.hog_module_study.evaluate", *original_command[2:]]
                print("EVAL " + shlex.join(command), flush=True)
                subprocess.run(command, cwd=root, check=True)
                if not evaluation_ready(parsed, model["variant"], dataset):
                    raise RuntimeError("Incomplete evaluation image count")
            reports(root, output, jobs, models)
    atomic_json(output / "suite_complete.json", dict(status="complete", models=5, datasets=len(DATASETS)))


def reject_active_jobs():
    scripts = {"train_experiment.py", "evaluate_experiment.py", "run_all_frequency_experiments.sh"}
    modules = {"scripts.run_frequency_validation_suite", "experiments.hog_module_study.train",
               "experiments.hog_module_study.evaluate", "experiments.hog_module_study.run"}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or path.name == str(os.getpid()):
            continue
        try:
            tokens = (path / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(token in modules or Path(token).name in scripts for token in tokens if token):
            raise RuntimeError(f"Another training/evaluation queue is active (PID{path.name}); wait, do not run concurrently")


def main():
    args = parser().parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) or args.epochs <= 2:
        raise ValueError("Use a safe tag and epochs>2")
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
            raise RuntimeError("Another GPU queue holds the workspace lock") from exc
        run(root, args)


if __name__ == "__main__":
    main()
