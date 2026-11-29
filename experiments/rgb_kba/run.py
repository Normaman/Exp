"""Serial offline queue: four matched continuations, paired PNG tests, reports."""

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

import numpy as np
import yaml

from utils.evaluation_progress import atomic_json, file_digest, load_progress, protocol_digest
from .model import ARMS
from .runtime import VARIANTS, setup


ROOT = Path(__file__).resolve().parents[2]
SEED = 20261013  # Preserve the existing scene-level train/validation split.
RGB_RUN = "state-restoration-state-v1-memfix-rgb-15-seed20261013"
OLD_TEST = Path("experiment_results/restoration_state/restoration-state-v1-memfix/best_rgb_test")
DATASETS = (
    ("enhance_lol", "enhance", "enhance/lol/input", None),
    ("denoise_bsd68_sigma15", "denoise", "denoise/bsd68", 15),
    ("denoise_bsd68_sigma25", "denoise", "denoise/bsd68", 25),
    ("denoise_bsd68_sigma50", "denoise", "denoise/bsd68", 50),
    ("derain_rain100l", "derain", "derain/Rain100L/input", None),
    ("dehaze_sots", "dehaze", "dehaze/input", None),
    ("deblur_gopro", "deblur", "deblur/gopro/input", None),
)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--tag", default="rgb-kba-v1-b2")
    result.add_argument("--phase", choices=("all", "train", "evaluate", "report"), default="all")
    result.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    result.add_argument("--epochs", type=int, default=15)
    result.add_argument("--batch-size", type=int, choices=(1, 2), default=2,
                        help="Microbatch size; accumulation is adjusted to keep effective batch=8")
    result.add_argument("--init-rgb", type=Path,
                        default=Path(f"experiment_checkpoints/{RGB_RUN}/best-macro-014-0.0823.ckpt"))
    result.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    result.add_argument("--gopro-root", type=Path, default=OLD_TEST / "sample_data")
    result.add_argument("--gopro-manifest", type=Path, default=OLD_TEST / "gopro_sample_manifest.json")
    result.add_argument("--output-root", type=Path, default=Path("experiment_results/rgb_kba"))
    result.add_argument("--tasks", nargs="+", choices=("enhance", "denoise", "derain", "dehaze", "deblur"),
                        default=["enhance", "denoise", "derain", "dehaze", "deblur"])
    result.add_argument("--dry-run", action="store_true")
    return result


def train_command(args, job, resume=False):
    command = [sys.executable, "-m", "experiments.rgb_kba.train",
               "--model-variant", VARIANTS[job["arm"]], "--run-name", job["run_name"],
               "--reference-backbone", str(args.init_rgb), "--seed", str(SEED),
               "--epochs", str(args.epochs), "--samples-per-epoch", "3072",
               "--sampling-strategy", "uniform_restoration", "--patch-size", "192",
               "--batch-size", str(args.batch_size), "--accumulate-grad-batches", str(8 // args.batch_size),
               "--num-workers", "2",
               "--precision", "16-mixed", "--warmup-epochs", "2", "--warmup-start-lr", "1e-6",
               "--lr", "5e-6", "--new-module-lr", "1e-4", "--cart-backbone-lr", "2e-6",
               "--cart-backbone-scope", "decoder_latent", "--cart-train-scope", "frequency",
               "--cart-task-weight", "0", "--cart-balance-weight", "0",
               "--validation-fraction", "0.10", "--validation-batch-size", "1",
               "--validation-regression-penalty", "2", "--checkpoint-policy", "compact"]
    return command + (["--resume", str(ROOT / "experiment_checkpoints" / job["run_name"] / "last.ckpt")]
                      if resume else ["--init-backbone", str(args.init_rgb)])


def training_status(args, job):
    directory = ROOT / "experiment_checkpoints" / job["run_name"]
    logs = ROOT / "experiment_logs" / job["run_name"]
    last, complete = directory / "last.ckpt", directory / "training_complete.json"
    if last.exists() or complete.exists():
        paths = sorted(logs.glob("version_*/hparams.yaml"))
        if not paths:
            raise RuntimeError(f"Missing training metadata: {logs}")
        expected = dict(model_variant=VARIANTS[job["arm"]], max_epochs=args.epochs,
                        learning_rate=5e-6, new_module_learning_rate=1e-4,
                        cart_backbone_learning_rate=2e-6, cart_backbone_scope="decoder_latent",
                        cart_train_scope="frequency", sampling_strategy="uniform_restoration",
                        warmup_epochs=2, warmup_start_lr=1e-6, cart_task_weight=0,
                        cart_balance_weight=0, kba_haze_tolerance=.02, kba_selection_version=1)
        for path in paths:
            actual = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            for key, value in expected.items():
                recorded = actual.get(key)
                try:
                    matches = (math.isclose(float(recorded), value, rel_tol=1e-8, abs_tol=1e-12)
                               if isinstance(value, (int, float)) else recorded == value)
                except (TypeError, ValueError):
                    matches = False
                if not matches:
                    raise RuntimeError(f"Changed training configuration: {path}, {key}={recorded}")
            for key in ("init_backbone", "reference_backbone"):
                value = actual.get(key)
                if key == "init_backbone" and value in (None, "null"):
                    continue
                source = Path(*value) if isinstance(value, list) else Path(value or "MISSING")
                if (ROOT / source).resolve() != args.init_rgb.resolve():
                    raise RuntimeError(f"RGB source changed: {path}, {key}")
    if complete.exists():
        marker = json.loads(complete.read_text())
        if (not last.exists() or marker.get("status") != "complete"
                or marker.get("requested_epochs") != args.epochs
                or marker.get("completed_epochs") != args.epochs
                or marker.get("global_step") != args.epochs * 384
                or marker.get("checkpoint_policy") != "compact"):
            raise RuntimeError(f"Invalid completion marker: {complete}")
        best_checkpoint(job)
        return "complete"
    if last.exists():
        return "resume"
    return "partial" if directory.exists() or logs.exists() else "new"


def best_checkpoint(job):
    paths = list((ROOT / "experiment_checkpoints" / job["run_name"]).glob("best-macro-*.ckpt"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one selected checkpoint for {job['run_name']}")
    return paths[0]


def choose_job(args, arm):
    for attempt in range(1000):
        suffix = f"-retry{attempt}" if attempt else ""
        job = dict(arm=arm, run_name=f"rgb-kba-{args.tag}-{arm}-{args.epochs}-seed{SEED}{suffix}")
        if training_status(args, job) != "partial":
            return job
    raise RuntimeError("Too many interrupted first-epoch runs")


def validate_gopro(args):
    manifest = json.loads(args.gopro_manifest.read_text())
    samples = manifest.get("samples", [])
    if manifest.get("seed") != 20261020 or manifest.get("num_images") != 100 or len(samples) != 100:
        raise RuntimeError("Expected the established seed-20261020 random-100 GoPro sample")
    for field, folder in (("input", "input"), ("target", "target")):
        expected = {Path(row[field]).name: Path(row[field]).resolve() for row in samples}
        actual = {path.name: path.resolve() for path in
                  (args.gopro_root / "deblur/gopro" / folder).iterdir() if path.is_file()}
        if len(expected) != 100 or actual != expected:
            raise RuntimeError(f"GoPro sample differs from its saved manifest: {folder}")


def evaluation_args(args, model, dataset, output):
    from evaluate_experiment import build_parser
    name, task, _, sigma = dataset
    root = args.gopro_root if task == "deblur" else args.data_root
    cli = ["--ckpt", str(model["checkpoint"]), "--model-variant", model["variant"],
           "--data-root", str(root), "--output-root", str(output / "evaluations"),
           "--result-name", f"{model['id']}--{name}", "--tasks", task,
           "--seed", "0", "--max-images", "0", "--save-images", "--resume-evaluation"]
    if sigma is not None:
        cli += ["--denoise-sigmas", str(sigma)]
    if task == "deblur":
        cli += ["--tile-size", "256", "--tile-overlap", "32", "--tile-batch-size", "1",
                "--tile-tasks", "deblur"]
    return build_parser().parse_args(cli), [sys.executable, "-m", "experiments.rgb_kba.evaluate", *cli]


def expected_ids(parsed, dataset):
    from evaluate_experiment import image_paths
    return {(dataset[0], str(path.resolve())) for path in image_paths(parsed.data_root / dataset[2])}


def read_piece(directory, parsed, dataset, old_reference=False):
    from utils.evaluation_progress import evaluation_protocol
    manifest_path = directory / "evaluation_manifest.json"
    if not manifest_path.exists():
        return None
    saved = json.loads(manifest_path.read_text())
    current = evaluation_protocol(parsed, parsed.model_variant)
    if old_reference:
        # Legacy RGB output has no new-study fingerprint, but every field it
        # DID record (including shared source code/data/noise/weights) must match.
        if not all(current.get(key) == value for key, value in saved.items()):
            return None
    elif saved != current:
        raise RuntimeError(f"Evaluation provenance changed; use a new --tag: {directory}")
    rows, _ = load_progress(directory, saved)
    rows = [row for row in rows if row["dataset"] == dataset[0]]
    actual = {(row["dataset"], str(Path(row["input"]).resolve())) for row in rows}
    return rows if actual == expected_ids(parsed, dataset) else None


def reusable_reference(args, dataset, output):
    from evaluate_experiment import build_parser
    name, task, _, _ = dataset
    root = args.gopro_root if task == "deblur" else args.data_root
    legacy_name = ("selected--deblur_gopro_random100_seed20261020" if task == "deblur"
                   else "selected--standard_tasks")
    directory = ROOT / OLD_TEST / "evaluations/cart_ablation_state_rgb" / legacy_name
    manifest_path = directory / "evaluation_manifest.json"
    if not manifest_path.is_file():
        return None
    if task == "deblur":
        # The same random100 has been exposed through two symlink directories.
        # Use the original recorded root only after resolving both pair lists.
        saved_root = Path(json.loads(manifest_path.read_text())["data_root"])
        for folder in ("input", "target"):
            current = args.gopro_root / "deblur/gopro" / folder
            previous = saved_root / "deblur/gopro" / folder
            if not previous.is_dir() or {p.resolve() for p in current.iterdir() if p.is_file()} != {
                    p.resolve() for p in previous.iterdir() if p.is_file()}:
                return None
        root = saved_root
    cli = ["--ckpt", str(args.init_rgb), "--model-variant", "cart_ablation_state_rgb",
           "--data-root", str(root), "--tasks", *( ["deblur"] if task == "deblur" else
                                                   ["enhance", "denoise", "derain", "dehaze"] ),
           "--seed", "0", "--save-images", "--resume-evaluation"]
    if task == "deblur":
        cli += ["--tile-size", "256", "--tile-overlap", "32", "--tile-tasks", "deblur"]
    parsed = build_parser().parse_args(cli)
    return directory if read_piece(directory, parsed, dataset, old_reference=True) is not None else None


def write_csv_atomic(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def paired_metrics(left, right):
    def keyed(rows):
        records = {(row["dataset"], Path(row["input"]).name): row for row in rows}
        if len(records) != len(rows):
            raise RuntimeError("Ambiguous paired image names")
        return records
    a, b = keyed(left), keyed(right)
    if a.keys() != b.keys() or not a:
        raise RuntimeError("Cannot compare different test images")
    keys = sorted(a)
    delta = np.array([float(a[key]["psnr"]) - float(b[key]["psnr"]) for key in keys])
    ssim = [float(a[key]["ssim"]) - float(b[key]["ssim"]) for key in keys]
    rng = np.random.default_rng(20261021)
    estimates = delta[rng.integers(0, len(delta), size=(2000, len(delta)))].mean(1)
    lower, upper = np.quantile(estimates, [.025, .975])
    return dict(num_images=len(delta), psnr_delta=float(delta.mean()), ssim_delta=float(np.mean(ssim)),
                wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                ci95_low=float(lower), ci95_high=float(upper))


def reports(args, output, jobs, records):
    metrics, comparisons, validation = [], [], []
    for model, pieces in records.items():
        for dataset, rows in pieces.items():
            metrics.append(dict(model=model, dataset=dataset, num_images=len(rows),
                                psnr=sum(float(row["psnr"]) for row in rows) / len(rows),
                                ssim=sum(float(row["ssim"]) for row in rows) / len(rows)))
    pairs = [(arm, "rgb_initial") for arm in args.arms]
    pairs += [(arm, "control") for arm in args.arms if arm != "control"]
    pairs += [("cross", "conv"), ("cross", "high")]
    for left, right in pairs:
        for dataset in sorted(records.get(left, {}).keys() & records.get(right, {}).keys()):
            comparisons.append(dict(comparison=f"{left}_minus_{right}", dataset=dataset,
                                    **paired_metrics(records[left][dataset], records[right][dataset])))
    for job in jobs:
        candidates = []
        for path in sorted((ROOT / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv")):
            with path.open(newline="") as handle:
                candidates += [row for row in csv.DictReader(handle) if row.get("val_score")]
        if candidates:
            best = max(candidates, key=lambda row: float(row["val_score"]))
            validation.append({"arm": job["arm"], **{key: best.get(key, "") for key in
                ("epoch", "val_score", "val_focus_delta_psnr", "val_haze_feasible", "val_focus_improved",
                 "val_delta_psnr_denoise", "val_delta_psnr_derain", "val_delta_psnr_dehaze")}})
    write_csv_atomic(output / "test_metrics.csv", metrics, ["model", "dataset", "num_images", "psnr", "ssim"])
    write_csv_atomic(output / "comparisons.csv", comparisons,
                     ["comparison", "dataset", "num_images", "psnr_delta", "ssim_delta", "wins", "losses",
                      "ci95_low", "ci95_high"])
    write_csv_atomic(output / "validation_summary.csv", validation,
                     ["arm", "epoch", "val_score", "val_focus_delta_psnr", "val_haze_feasible", "val_focus_improved",
                      "val_delta_psnr_denoise", "val_delta_psnr_derain", "val_delta_psnr_dehaze"])


def configuration(args):
    paths = [*sorted((ROOT / "experiments/rgb_kba").glob("*.py")),
             *sorted((ROOT / "experiments/restoration_state").glob("*.py")),
             ROOT / "train_experiment.py", ROOT / "evaluate_experiment.py",
             ROOT / "scripts/run_rgb_kba_study.sh", *sorted((ROOT / "net").glob("*.py")),
             *sorted((ROOT / "utils").glob("*.py"))]
    return dict(version=2, seed=SEED, epochs=args.epochs, arms=args.arms, tasks=args.tasks,
                samples_per_epoch=3072, patch_size=192, batch_size=args.batch_size,
                accumulation=8 // args.batch_size, effective_batch=8, updates_per_epoch=384,
                validation_batch_size=1, num_workers=2, precision="16-mixed",
                init_rgb=str(args.init_rgb), checkpoint_sha256=file_digest(args.init_rgb),
                data_root=str(args.data_root), gopro_root=str(args.gopro_root),
                gopro_manifest_sha256=file_digest(args.gopro_manifest) if "deblur" in args.tasks else None,
                source_sha256=protocol_digest([(str(path.relative_to(ROOT)), file_digest(path)) for path in paths]),
                lists_sha256=protocol_digest([(str(path.relative_to(ROOT)), file_digest(path))
                    for path in sorted((ROOT / "data_reduced/lists").rglob("*.txt"))]))


def run(args):
    setup()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) or args.epochs <= 2:
        raise ValueError("Use a simple tag and at least three continuation epochs")
    if len(set(args.arms)) != len(args.arms) or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Duplicate arm/task")
    for name in ("init_rgb", "data_root", "gopro_root", "gopro_manifest", "output_root"):
        setattr(args, name, getattr(args, name).resolve())
    if not args.init_rgb.is_file():
        raise FileNotFoundError(args.init_rgb)
    if "deblur" in args.tasks and args.phase != "train":
        validate_gopro(args)
    output = args.output_root / args.tag
    config = configuration(args)
    manifest_path = output / "suite_manifest.json"
    saved = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if saved and saved["configuration"] != config:
        raise RuntimeError("Study inputs, code or recipe changed; use a new --tag")
    jobs = saved["jobs"] if saved else [choose_job(args, arm) for arm in args.arms]
    for index, job in enumerate(jobs):
        if training_status(args, job) == "partial":
            jobs[index] = choose_job(args, job["arm"])
    if args.dry_run:
        print(f"RGB source: {args.init_rgb}\nOutput: {output}\nPhase: {args.phase}")
        print(f"Train microbatch={args.batch_size}, accumulation={8 // args.batch_size}, "
              f"batches/epoch={3072 // args.batch_size}, updates/epoch=384; validation batch=1")
        for job in jobs:
            state = training_status(args, job)
            print(f"\n[{job['arm']}] {state}")
            if state != "complete":
                print(shlex.join(train_command(args, job, resume=state == "resume")))
        print("\nTests: LOL15, BSD68 x3, Rain100L100, SOTS500, established random100 GoPro.")
        print("PNG + paired metrics update after each test condition. Dry-run wrote nothing.")
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / "suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(manifest_path, dict(configuration=config, jobs=jobs))
        if args.phase in {"all", "train"}:
            for job in jobs:
                state = training_status(args, job)
                if state != "complete":
                    command = train_command(args, job, resume=state == "resume")
                    print(shlex.join(command), flush=True)
                    subprocess.run(command, cwd=ROOT, check=True)
                    if training_status(args, job) != "complete":
                        raise RuntimeError(f"Training did not complete: {job['arm']}")
        if args.phase == "train":
            reports(args, output, jobs, {})
            return
        models = [dict(id="rgb_initial", variant="cart_ablation_state_rgb", checkpoint=args.init_rgb)]
        for job in jobs:
            if training_status(args, job) != "complete":
                if args.phase == "report":
                    continue
                raise RuntimeError(f"Train {job['arm']} before evaluating it")
            models.append(dict(id=job["arm"], variant=VARIANTS[job["arm"]], checkpoint=best_checkpoint(job)))
        records = {model["id"]: {} for model in models}
        for dataset in DATASETS:
            if dataset[1] not in args.tasks:
                continue
            for model in models:
                parsed, command = evaluation_args(args, model, dataset, output)
                directory = parsed.output_root / model["variant"] / parsed.result_name
                rows = None
                if model["id"] == "rgb_initial":
                    old = reusable_reference(args, dataset, output)
                    if old is not None:
                        with (old / "per_image_metrics.csv").open(newline="") as handle:
                            rows = [row for row in csv.DictReader(handle) if row["dataset"] == dataset[0]]
                        print(f"Reusing verified RGB results: {dataset[0]}", flush=True)
                if rows is None:
                    rows = read_piece(directory, parsed, dataset)
                if rows is None and args.phase != "report":
                    print(shlex.join(command), flush=True)
                    try:
                        subprocess.run(command, cwd=ROOT, check=True)
                    finally:
                        # Completed conditions remain available if interrupted.
                        reports(args, output, jobs, records)
                    rows = read_piece(directory, parsed, dataset)
                    if rows is None:
                        raise RuntimeError(f"Evaluation is incomplete: {directory}")
                if rows is not None:
                    records[model["id"]][dataset[0]] = rows
                    reports(args, output, jobs, records)
                    print(f"Updated metrics: {model['id']} / {dataset[0]} ({len(rows)} images)", flush=True)
        reports(args, output, jobs, records)


def main():
    os.chdir(ROOT)
    setup()
    run(parser().parse_args())


if __name__ == "__main__":
    main()
