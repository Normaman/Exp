"""Offline serial replacement study: control / single / multi, then PNG tests.

Default: 15 additional epochs per arm, 3072 samples/epoch, effective batch 8.
No expert modules. Test order: LOL, noise, rain, haze, blur. Large datasets
use a fixed random100 manifest, not the first100. --dry-run performs no writes.
--phase train/evaluate/report separates stages; reruns resume completed epochs
and per-image evaluation. Only last + one validation-best checkpoint per arm.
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

import numpy as np
import yaml

from experiments.rgb_kba import run as common
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .model import ARMS
from .runtime import VARIANTS, setup

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261013
SAMPLE_SEED = 20261020


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--tag", default="rgb-msfn-v1-b2")
    result.add_argument("--phase", choices=("all", "train", "evaluate", "report"), default="all")
    result.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    result.add_argument("--epochs", type=int, default=15)
    result.add_argument("--batch-size", type=int, choices=(1, 2), default=2)
    result.add_argument("--lr", type=float, default=5e-6, help="Pretrained frequency and RGB heads")
    result.add_argument("--backbone-lr", type=float, default=2e-6)
    result.add_argument("--replacement-lr", type=float, default=1e-4)
    result.add_argument("--init-rgb", type=Path, default=Path(
        f"experiment_checkpoints/{common.RGB_RUN}/best-macro-014-0.0823.ckpt"))
    result.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    result.add_argument("--gopro-root", type=Path, default=common.OLD_TEST / "sample_data")
    result.add_argument("--gopro-manifest", type=Path, default=common.OLD_TEST / "gopro_sample_manifest.json")
    result.add_argument("--output-root", type=Path, default=Path("experiment_results/rgb_msfn"))
    result.add_argument("--tasks", nargs="+", choices=("enhance", "denoise", "derain", "dehaze", "deblur"),
                        default=["enhance", "denoise", "derain", "dehaze", "deblur"])
    result.add_argument("--dry-run", action="store_true")
    return result


def train_command(args, job, resume=False):
    command = [sys.executable, "-m", "experiments.rgb_msfn.train",
               "--model-variant", VARIANTS[job["arm"]], "--run-name", job["run_name"],
               "--reference-backbone", str(args.init_rgb), "--seed", str(SEED),
               "--epochs", str(args.epochs), "--samples-per-epoch", "3072",
               "--sampling-strategy", "uniform_restoration", "--patch-size", "192",
               "--batch-size", str(args.batch_size), "--accumulate-grad-batches", str(8 // args.batch_size),
               "--num-workers", "2", "--precision", "16-mixed",
               "--warmup-epochs", "2", "--warmup-start-lr", "1e-6",
               "--lr", str(args.lr), "--new-module-lr", str(args.replacement_lr),
               "--cart-backbone-lr", str(args.backbone_lr),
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
                        learning_rate=args.lr, new_module_learning_rate=args.replacement_lr,
                        cart_backbone_learning_rate=args.backbone_lr, cart_backbone_scope="decoder_latent",
                        cart_train_scope="frequency", sampling_strategy="uniform_restoration",
                        warmup_epochs=2, warmup_start_lr=1e-6, cart_task_weight=0,
                        cart_balance_weight=0, kba_haze_tolerance=.02, kba_selection_version=1,
                        msfn_study_version=1)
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
        raise RuntimeError(f"Expected one selected trained checkpoint for {job['run_name']}")
    return paths[0]


def choose_job(args, arm):
    for attempt in range(1000):
        suffix = f"-retry{attempt}" if attempt else ""
        job = dict(arm=arm, run_name=f"rgb-msfn-{args.tag}-{arm}-{args.epochs}-seed{SEED}{suffix}")
        if training_status(args, job) != "partial":
            return job
    raise RuntimeError("Too many interrupted first-epoch runs")


def haze_sample(args):
    """Describe a fixed random sample without writes or changes to source data."""
    from evaluate_experiment import image_paths, find_target
    inputs = image_paths(args.data_root / "dehaze/input")
    count = min(100, len(inputs))
    if not count:
        raise ValueError("Empty haze dataset")
    selected = sorted(np.random.default_rng(SAMPLE_SEED).choice(len(inputs), count, replace=False))
    samples, inventory = [], []
    for path in inputs:
        target = find_target("dehaze", path, args.data_root / "dehaze/target")
        for source in (path, target):
            stat = source.stat()
            inventory.append((str(source.resolve()), stat.st_size, stat.st_mtime_ns))
    for index in selected:
        path = inputs[index]
        target = find_target("dehaze", path, args.data_root / "dehaze/target")
        samples.append(dict(input=str(path.resolve()), input_name=path.name,
                            target=str(target.resolve()), target_name=target.name))
    return dict(seed=SAMPLE_SEED, num_images=count, population=len(inputs), samples=samples,
                inventory_sha256=protocol_digest(inventory), strategy="uniform random without replacement")


def prepare_haze(output, manifest):
    path = output / "haze_sample_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Haze sampling/data changed; use a new --tag")
    root = output / "sample_data/dehaze"
    for item in manifest["samples"]:
        for field in ("input", "target"):
            directory = root / field
            directory.mkdir(parents=True, exist_ok=True)
            link = directory / item[field + "_name"]
            if link.is_symlink() or link.exists():
                if not link.is_symlink() or link.resolve() != Path(item[field]):
                    raise RuntimeError(f"Refusing to replace sample file: {link}")
            else:
                link.symlink_to(item[field])
    for field in ("input", "target"):
        expected = {item[field + "_name"] for item in manifest["samples"]}
        if {p.name for p in (root / field).iterdir()} != expected:
            raise RuntimeError(f"Unexpected haze sample files: {root / field}")
    atomic_json(path, manifest)


def evaluation_args(args, model, dataset, output):
    local = argparse.Namespace(**vars(args))
    if dataset[1] == "dehaze":
        local.data_root = output / "sample_data"
    parsed, command = common.evaluation_args(local, model, dataset, output)
    command[2] = "experiments.rgb_msfn.evaluate"
    return parsed, command, local


def validation_best(job):
    rows = []
    for path in sorted((ROOT / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv")):
        with path.open(newline="") as handle:
            rows.extend(row for row in csv.DictReader(handle) if row.get("val_score"))
    if any(not math.isfinite(float(row["val_score"])) for row in rows):
        raise RuntimeError(f"Nonfinite validation score: {job['run_name']}")
    return max(rows, key=lambda row: float(row["val_score"])) if rows else None


def selection(args, job):
    """Initial RGB is an actual score-zero candidate, never a forced regression."""
    best = validation_best(job)
    candidate = dict(model="rgb_initial", variant="cart_ablation_state_rgb",
                     checkpoint=str(args.init_rgb), validation_score=0., selected_epoch=None)
    if best and float(best["val_score"]) > 0 and float(best["val_haze_feasible"]) == 1:
        candidate = dict(model=job["arm"], variant=VARIANTS[job["arm"]],
                         checkpoint=str(best_checkpoint(job)), validation_score=float(best["val_score"]),
                         selected_epoch=int(float(best["epoch"])))
    return dict(arm=job["arm"], selected=candidate,
                trained_best_score=float(best["val_score"]) if best else None,
                training_complete=training_status(args, job) == "complete",
                rule="Initial RGB score=0; replace only if val_score>0 and haze guard passes. Test never selects.")


def paired_metrics(left, right):
    result = common.paired_metrics(left, right)
    # Preserve image-weighted mean; bootstrap entire scenes for repeated hazy
    # variants / video frames instead of pretending each is an independent scene.
    indexed = {Path(row["input"]).name: row for row in right}
    groups = {}
    dataset = left[0]["dataset"]
    for row in left:
        path = Path(row["input"])
        scene = (path.stem.split("_")[0] if dataset == "dehaze_sots" else
                 path.stem.rsplit("_", 1)[0] if dataset == "deblur_gopro" else path.name)
        groups.setdefault(scene, []).append(float(row["psnr"]) - float(indexed[path.name]["psnr"]))
    values = list(groups.values())
    count = len(values)
    result["num_scenes"] = count
    if count < 2:
        result.update(ci95_low=None, ci95_high=None)
        return result
    sums, sizes = np.array([sum(v) for v in values]), np.array([len(v) for v in values])
    indices = np.random.default_rng(SEED).integers(count, size=(2000, count))
    low, high = np.quantile(sums[indices].sum(1) / sizes[indices].sum(1), [.025, .975])
    result.update(ci95_low=float(low), ci95_high=float(high))
    return result


def reports(args, output, jobs, records):
    metrics, comparisons, validation = [], [], []
    for model, pieces in (records or {}).items():
        for dataset, rows in pieces.items():
            metrics.append(dict(model=model, dataset=dataset, num_images=len(rows),
                                psnr=sum(float(r["psnr"]) for r in rows) / len(rows),
                                ssim=sum(float(r["ssim"]) for r in rows) / len(rows)))
    pairs = [(arm, "rgb_initial") for arm in args.arms]
    pairs += [(arm, "control") for arm in args.arms if arm != "control"]
    pairs += [("multi", "single")]
    for left, right in pairs:
        for dataset in sorted((records or {}).get(left, {}).keys() & (records or {}).get(right, {}).keys()):
            comparisons.append(dict(comparison=f"{left}_minus_{right}", dataset=dataset,
                                    **paired_metrics(records[left][dataset], records[right][dataset])))
    choices = []
    for job in jobs:
        best = validation_best(job)
        if best:
            validation.append(dict(arm=job["arm"], **{k: best.get(k, "") for k in
                ("epoch", "val_score", "val_delta_psnr_denoise", "val_delta_psnr_derain", "val_delta_psnr_dehaze")}))
        choices.append(selection(args, job))
    if records is not None:
        common.write_csv_atomic(output / "test_metrics.csv", metrics, ["model", "dataset", "num_images", "psnr", "ssim"])
        common.write_csv_atomic(output / "comparisons.csv", comparisons,
            ["comparison", "dataset", "num_images", "num_scenes", "psnr_delta", "ssim_delta", "wins", "losses",
             "ci95_low", "ci95_high"])
    common.write_csv_atomic(output / "validation_summary.csv", validation,
        ["arm", "epoch", "val_score", "val_delta_psnr_denoise", "val_delta_psnr_derain", "val_delta_psnr_dehaze"])
    atomic_json(output / "selection.json", dict(initial_rgb_score=0, choices=choices,
        note="Trained weights are tested as diagnostics even when initial RGB remains selected. No test selection."))


def configuration(args, haze):
    sources = [*sorted(Path(__file__).parent.glob("*.py")),
               *sorted((ROOT / "experiments/rgb_kba").glob("*.py")),
               *sorted((ROOT / "experiments/restoration_state").glob("*.py")),
               *sorted((ROOT / "net").glob("*.py")), *sorted((ROOT / "utils").glob("*.py")),
               ROOT / "train_experiment.py", ROOT / "evaluate_experiment.py",
               ROOT / "scripts/run_rgb_msfn_study.sh"]
    # glob */*.txt also traverses the symlinked task-list subdirectories.
    lists = sorted((ROOT / "data_reduced/lists").glob("*/*.txt"))
    if not lists:
        raise RuntimeError("No training lists found; refusing an empty data fingerprint")
    return dict(version=1, arms=args.arms, tasks=args.tasks, seed=SEED, epochs=args.epochs,
                batch_size=args.batch_size, accumulation=8 // args.batch_size, samples_per_epoch=3072,
                updates_per_epoch=384, patch_size=192, precision="16-mixed", validation_batch_size=1,
                learning_rate=args.lr, backbone_lr=args.backbone_lr, replacement_lr=args.replacement_lr,
                init_rgb=str(args.init_rgb), checkpoint_sha256=file_digest(args.init_rgb),
                data_root=str(args.data_root), gopro_root=str(args.gopro_root),
                gopro_manifest_sha256=file_digest(args.gopro_manifest) if "deblur" in args.tasks else None,
                haze_sample=haze,
                source_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in sources]),
                lists_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in lists]))


def run(args):
    setup()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) or args.epochs <= 2:
        raise ValueError("Use a simple tag and at least three continuation epochs")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.backbone_lr, args.replacement_lr)):
        raise ValueError("Learning rates must be finite/positive")
    if len(set(args.arms)) != len(args.arms) or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Duplicate arm/task")
    for name in ("init_rgb", "data_root", "gopro_root", "gopro_manifest", "output_root"):
        setattr(args, name, getattr(args, name).resolve())
    if not args.init_rgb.is_file():
        raise FileNotFoundError(args.init_rgb)
    if "deblur" in args.tasks:
        common.validate_gopro(args)
    output = args.output_root / args.tag
    haze = haze_sample(args) if "dehaze" in args.tasks else None
    config = configuration(args, haze)
    manifest = output / "suite_manifest.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    if saved and saved["configuration"] != config:
        raise RuntimeError("Study inputs/code/recipe changed; use a new --tag")
    jobs = saved["jobs"] if saved else [choose_job(args, arm) for arm in args.arms]
    if args.phase in {"all", "train"}:
        jobs = [choose_job(args, j["arm"]) if training_status(args, j) == "partial" else j for j in jobs]
    if args.dry_run:
        print(f"Output: {output}\nPhase: {args.phase}; no writes")
        print(f"{3072 // args.batch_size} batches/epoch; effective batch=8; 384 updates/epoch")
        print("Replace only refinement[2:4].ffn. Single/multi start with NEW random FFNs, not output equivalence.")
        for job in jobs:
            state = training_status(args, job)
            print(f"[{job['arm']}] {state}")
            if state != "complete" and args.phase in {"all", "train"}:
                print(shlex.join(train_command(args, job, resume=state == "resume")))
        print("Tests: LOL15, BSD68x3, Rain100L100, SOTS random100, established GoPro random100; PNG enabled.")
        print("Initial RGB score=0 is always a candidate. Selected by validation only.")
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / "suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(manifest, dict(configuration=config, jobs=jobs))
        if args.phase in {"all", "train"}:
            for job in jobs:
                state = training_status(args, job)
                if state != "complete":
                    command = train_command(args, job, resume=state == "resume")
                    print(shlex.join(command), flush=True)
                    subprocess.run(command, cwd=ROOT, check=True)
                    if training_status(args, job) != "complete":
                        raise RuntimeError(f"Training did not complete: {job['arm']}")
                reports(args, output, jobs, None)
        if args.phase == "train":
            return
        if haze is not None:
            if args.phase != "report":
                prepare_haze(output, haze)
        models = [dict(id="rgb_initial", variant="cart_ablation_state_rgb", checkpoint=args.init_rgb)]
        for job in jobs:
            if training_status(args, job) == "complete":
                models.append(dict(id=job["arm"], variant=VARIANTS[job["arm"]], checkpoint=best_checkpoint(job)))
            elif args.phase != "report":
                raise RuntimeError(f"Train {job['arm']} before evaluating it")
        records = {m["id"]: {} for m in models}
        for dataset in common.DATASETS:
            if dataset[1] not in args.tasks:
                continue
            if (args.phase == "report" and dataset[1] == "dehaze"
                    and not (output / "sample_data/dehaze/input").is_dir()):
                continue
            for model in models:
                parsed, command, local = evaluation_args(args, model, dataset, output)
                directory = parsed.output_root / model["variant"] / parsed.result_name
                rows = None
                # Legacy SOTS was full500, and its multi-task manifest uses
                # the full root. It cannot describe this random100-only root.
                if model["id"] == "rgb_initial" and dataset[1] != "dehaze":
                    old = common.reusable_reference(local, dataset, output)
                    if old is not None:
                        with (old / "per_image_metrics.csv").open(newline="") as handle:
                            rows = [r for r in csv.DictReader(handle) if r["dataset"] == dataset[0]]
                if rows is None:
                    rows = common.read_piece(directory, parsed, dataset)
                if rows is None and args.phase != "report":
                    print(shlex.join(command), flush=True)
                    try:
                        subprocess.run(command, cwd=ROOT, check=True)
                    finally:
                        reports(args, output, jobs, records)
                    rows = common.read_piece(directory, parsed, dataset)
                    if rows is None:
                        raise RuntimeError(f"Incomplete evaluation: {directory}")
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
