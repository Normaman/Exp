"""Serial six-arm offline study, PNG tests and per-condition paired reports.

All arms start from one fixed-frequency baseline. Default tests use complete
LOL/BSD68/Rain100L and seeded random100 SOTS/GoPro, with a saved sample manifest.
--dry-run does not create files or launch training. Re-running resumes epochs
and verified image progress. Checkpoint policy is one best-macro plus last.
"""

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys

import yaml

from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .model import ARMS
from .runtime import ROOT, VARIANTS, setup, source_paths

SEED = 20261013
SAMPLE_SEED = 20261020
DATASETS = (
    ("enhance_lol", "enhance", "enhance/lol/input", None),
    ("denoise_bsd68_sigma15", "denoise", "denoise/bsd68", 15),
    ("denoise_bsd68_sigma25", "denoise", "denoise/bsd68", 25),
    ("denoise_bsd68_sigma50", "denoise", "denoise/bsd68", 50),
    ("derain_rain100l", "derain", "derain/Rain100L/input", None),
    ("dehaze_sots", "dehaze", "dehaze/input", None),
    ("deblur_gopro", "deblur", "deblur/gopro/input", None),
)
PAIRS = (("baseline", "initial"), ("rgb", "baseline"), ("coarse", "rgb"),
         ("conv", "coarse"), ("high", "coarse"), ("joint", "high"),
         ("joint", "conv"), ("joint", "baseline"))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="band-residual-v1")
    p.add_argument("--phase", choices=("all", "train", "evaluate", "report"), default="all")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, choices=(1, 2), default=1)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--init-backbone", type=Path, default=Path(
        "experiment_checkpoints/state-restoration-state-v1-memfix-baseline-15-seed20261013/"
        "best-macro-012-0.0789.ckpt"))
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--backbone-lr", type=float, default=2e-6)
    p.add_argument("--new-module-lr", type=float, default=1e-4)
    p.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    p.add_argument("--output-root", type=Path, default=Path("experiment_results/band_residual"))
    p.add_argument("--max-test-images", type=int, default=100,
                   help="Seeded random cap per condition; 0 means full test sets.")
    p.add_argument("--tasks", nargs="+", choices=("enhance", "denoise", "derain", "dehaze", "deblur"),
                   default=["enhance", "denoise", "derain", "dehaze", "deblur"])
    p.add_argument("--dry-run", action="store_true")
    return p


def train_command(args, job, resume=False):
    command = [sys.executable, "-m", "experiments.band_residual.train",
        "--model-variant", VARIANTS[job["arm"]], "--run-name", job["run_name"],
        "--reference-backbone", str(args.init_backbone), "--seed", str(SEED),
        "--epochs", str(args.epochs), "--samples-per-epoch", "3072",
        "--sampling-strategy", "uniform_restoration", "--patch-size", "192",
        "--batch-size", str(args.batch_size), "--accumulate-grad-batches", str(8 // args.batch_size),
        "--num-workers", str(args.num_workers), "--precision", "16-mixed",
        "--warmup-epochs", "0", "--warmup-start-lr", "0",
        "--lr", str(args.lr), "--new-module-lr", str(args.new_module_lr),
        "--cart-backbone-lr", str(args.backbone_lr), "--cart-backbone-scope", "decoder_latent",
        "--cart-train-scope", "frequency", "--cart-task-weight", "0", "--cart-balance-weight", "0",
        "--validation-fraction", ".10", "--validation-batch-size", "1",
        "--validation-regression-penalty", "2", "--checkpoint-policy", "compact"]
    return command + (["--resume", str(ROOT / "experiment_checkpoints" / job["run_name"] / "last.ckpt")]
                      if resume else ["--init-backbone", str(args.init_backbone)])


def best_checkpoint(job):
    paths = list((ROOT / "experiment_checkpoints" / job["run_name"]).glob("best-macro-*.ckpt"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one validation-selected best checkpoint: {job['run_name']}")
    return paths[0]


def training_status(args, job):
    directory = ROOT / "experiment_checkpoints" / job["run_name"]
    logs = ROOT / "experiment_logs" / job["run_name"]
    last, complete = directory / "last.ckpt", directory / "training_complete.json"
    if last.exists() or complete.exists():
        paths = sorted(logs.glob("version_*/hparams.yaml"))
        if not paths:
            raise RuntimeError(f"Missing training metadata: {logs}")
        expected = dict(model_variant=VARIANTS[job["arm"]], max_epochs=args.epochs,
            learning_rate=args.lr, new_module_learning_rate=args.new_module_lr,
            cart_backbone_learning_rate=args.backbone_lr, cart_backbone_scope="decoder_latent",
            cart_train_scope="frequency", sampling_strategy="uniform_restoration",
            warmup_epochs=0, warmup_start_lr=0, cart_task_weight=0, cart_balance_weight=0,
            band_residual_version=1, loss="final_L1_only", updates_per_epoch=384,
            lr_schedule="proportional_step_warmup_cosine_0.1", data_stream_version=1)
        for path in paths:
            actual = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            for key, value in expected.items():
                try:
                    matches = (math.isclose(float(actual.get(key)), value, rel_tol=1e-8, abs_tol=1e-12)
                               if isinstance(value, (int, float)) else actual.get(key) == value)
                except (TypeError, ValueError):
                    matches = False
                if not matches:
                    raise RuntimeError(f"Changed training setting: {path}, {key}")
            for key in ("init_backbone", "reference_backbone"):
                value = actual.get(key)
                if key == "init_backbone" and value in (None, "null"):
                    continue
                source = Path(*value) if isinstance(value, list) else Path(value or "MISSING")
                if source.resolve() != args.init_backbone.resolve():
                    raise RuntimeError(f"Changed common checkpoint: {path}, {key}")
    if complete.exists():
        saved = json.loads(complete.read_text())
        if (saved.get("status") != "complete" or saved.get("completed_epochs") != args.epochs
                or saved.get("requested_epochs") != args.epochs
                or saved.get("global_step") != 384 * args.epochs
                or saved.get("checkpoint_policy") != "compact"):
            raise RuntimeError(f"Invalid completion budget: {complete}")
        best_checkpoint(job)
        return "complete"
    if last.exists():
        return "resume"
    return "partial" if directory.exists() or logs.exists() else "new"


def choose_job(args, arm):
    for attempt in range(1000):
        suffix = f"-retry{attempt}" if attempt else ""
        job = dict(arm=arm, run_name=f"band-residual-{args.tag}-{arm}-{args.epochs}-seed{SEED}{suffix}")
        if training_status(args, job) != "partial":
            return job
    raise RuntimeError("Too many incomplete first-epoch runs")


def initial_variant(path):
    import torch
    from evaluate_experiment import clean_state_dict
    state = clean_state_dict(torch.load(path, map_location="cpu", weights_only=False, mmap=True))
    if "_state_study_arm" in state:
        if int(state["_state_study_arm"]) != 0:
            raise ValueError("The common start must be the fixed baseline, not RGB")
        return "cart_ablation_state_baseline"
    if "_band_residual_arm" in state:
        if int(state["_band_residual_arm"]) != 0:
            raise ValueError("The common start must be a baseline")
        return VARIANTS["baseline"]
    if any(".band_cutoff." in k for k in state):
        return "cart_ablation_frequency_fixed"
    raise ValueError("This study starts from a trained fixed-frequency baseline. Use the default baseline checkpoint.")


def sample_plan(args):
    from evaluate_experiment import image_paths, find_target
    plan = {}
    for name, task, folder, _ in DATASETS:
        if task not in args.tasks or task in plan:
            continue
        images = image_paths(args.data_root / folder)
        if not images:
            raise RuntimeError(f"Empty test folder: {folder}")
        count = min(args.max_test_images or len(images), len(images))
        selected = sorted(random.Random(SAMPLE_SEED).sample(images, count), key=lambda p: p.name)
        records = []
        for image in selected:
            target = image if task == "denoise" else find_target(
                task, image, (args.data_root / folder).parent / "target")
            records.append(dict(input=str(image.resolve()), target=str(target.resolve())))
        plan[task] = dict(folder=folder, source_count=len(images), samples=records)
    return dict(seed=SAMPLE_SEED, cap=args.max_test_images, tasks=plan)


def prepare_samples(args, output, plan):
    roots = {}
    for task, entry in plan["tasks"].items():
        if len(entry["samples"]) == entry["source_count"]:
            roots[task] = args.data_root
            continue
        roots[task] = output / "sample_data"
        folder = Path(entry["folder"])
        for item in entry["samples"]:
            pairs = [(folder, Path(item["input"]))]
            if task != "denoise":
                pairs.append((folder.parent / "target", Path(item["target"])))
            for relative, original in pairs:
                link = roots[task] / relative / original.name
                link.parent.mkdir(parents=True, exist_ok=True)
                if link.is_symlink() and link.resolve() == original:
                    continue
                if link.exists() or link.is_symlink():
                    raise RuntimeError(f"Sample path already points elsewhere: {link}")
                link.symlink_to(original)
        for relative in ([folder] if task == "denoise" else [folder, folder.parent / "target"]):
            actual = {p.name for p in (roots[task] / relative).iterdir() if p.is_file()}
            expected = {Path(r["input" if relative == folder else "target"]).name for r in entry["samples"]}
            if actual != expected:
                raise RuntimeError(f"Unexpected extra files in sample folder: {relative}")
    atomic_json(output / "test_sample_manifest.json", plan)
    return roots


def evaluation_args(model, dataset, output, roots):
    from evaluate_experiment import build_parser
    name, task, _, sigma = dataset
    cli = ["--ckpt", str(model["checkpoint"].resolve()), "--model-variant", model["variant"],
           "--data-root", str(roots[task].resolve()), "--output-root", str(output / "evaluations"),
           "--result-name", f"{model['id']}--{name}", "--tasks", task, "--seed", "0",
           "--save-images", "--resume-evaluation"]
    if sigma is not None:
        cli += ["--denoise-sigmas", str(sigma)]
    if task == "deblur":
        cli += ["--tile-size", "256", "--tile-overlap", "32", "--tile-batch-size", "1", "--tile-tasks", "deblur"]
    return build_parser().parse_args(cli), [sys.executable, "-m", "experiments.band_residual.evaluate", *cli]


def reports(output, jobs, records):
    from experiments.rgb_kba.run import write_csv_atomic
    metrics, comparisons, validation = [], [], []
    for model, pieces in records.items():
        for name, rows in pieces.items():
            metrics.append(dict(model=model, dataset=name, num_images=len(rows),
                psnr=sum(float(r["psnr"]) for r in rows) / len(rows),
                ssim=sum(float(r["ssim"]) for r in rows) / len(rows)))
        if len(pieces) == 7:
            model_rows = [r for r in metrics if r["model"] == model]
            metrics.append(dict(model=model, dataset="seven_condition_macro", num_images="",
                psnr=sum(r["psnr"] for r in model_rows) / 7, ssim=sum(r["ssim"] for r in model_rows) / 7))
    for left, right in PAIRS:
        for dataset in sorted(records.get(left, {}).keys() & records.get(right, {}).keys()):
            def keyed(rows):
                values = {Path(r["input"]).name: r for r in rows}
                if len(values) != len(rows):
                    raise RuntimeError("Duplicate image rows; cannot produce paired metrics")
                return values
            a, b = keyed(records[left][dataset]), keyed(records[right][dataset])
            if not a or a.keys() != b.keys():
                raise RuntimeError("Paired test image IDs differ")
            delta = [float(a[k]["psnr"]) - float(b[k]["psnr"]) for k in a]
            comparisons.append(dict(comparison=f"{left}_minus_{right}", dataset=dataset,
                num_images=len(a), psnr_delta=sum(delta) / len(a),
                ssim_delta=sum(float(a[k]["ssim"])-float(b[k]["ssim"]) for k in a) / len(a),
                wins=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta)))
    for job in jobs:
        rows = []
        for path in sorted((ROOT / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv")):
            with path.open(newline="") as f:
                rows += [r for r in csv.DictReader(f) if r.get("val_score")]
        if rows:
            best = max(rows, key=lambda r: float(r["val_score"]))
            validation.append(dict(arm=job["arm"], epoch=best["epoch"], val_score=best["val_score"],
                                   val_macro_delta_psnr=best["val_macro_delta_psnr"]))
    write_csv_atomic(output / "test_metrics.csv", metrics, ["model", "dataset", "num_images", "psnr", "ssim"])
    write_csv_atomic(output / "comparisons.csv", comparisons,
                     ["comparison", "dataset", "num_images", "psnr_delta", "ssim_delta", "wins", "losses"])
    write_csv_atomic(output / "validation_summary.csv", validation, ["arm", "epoch", "val_score", "val_macro_delta_psnr"])


def configuration(args, plan):
    lists = sorted((ROOT / "data_reduced/lists").rglob("*.txt"))
    return dict(version=1, tag=args.tag, arms=args.arms, tasks=args.tasks, epochs=args.epochs,
        seed=SEED, batch_size=args.batch_size, accumulation=8 // args.batch_size, num_workers=args.num_workers,
        samples_per_epoch=3072, patch_size=192, scope="decoder_latent+frequency", loss="final_L1_only",
        lr=args.lr, backbone_lr=args.backbone_lr, new_module_lr=args.new_module_lr,
        init_checkpoint=str(args.init_backbone), checkpoint_sha256=file_digest(args.init_backbone),
        source_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in source_paths()]),
        lists_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in lists]),
        data_root=str(args.data_root), sample_manifest=plan)


def reject_active_jobs():
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or path.name == str(os.getpid()):
            continue
        try:
            tokens = (path / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(token.startswith("experiments.") and token.endswith((".train", ".evaluate", ".run", ".audit"))
               or Path(token).name in {"train_experiment.py", "evaluate_experiment.py"} for token in tokens if token):
            raise RuntimeError(f"Another experiment is active (PID {path.name}); start this suite when it has finished")


def run(args):
    from experiments.rgb_kba.run import read_piece
    setup()
    if (not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) or args.epochs < 3
            or args.max_test_images < 0 or args.num_workers < 0):
        raise ValueError("Use a safe tag, >=3 epochs and nonnegative sample/worker counts")
    if len(set(args.arms)) != len(args.arms) or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Duplicate arm/task")
    for key in ("init_backbone", "data_root", "output_root"):
        setattr(args, key, getattr(args, key).resolve())
    if not args.init_backbone.is_file():
        raise FileNotFoundError(args.init_backbone)
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.backbone_lr, args.new_module_lr)):
        raise ValueError("Learning rates must be positive and finite")
    initial_variant(args.init_backbone)
    plan = sample_plan(args)
    # Keep the sample protocol identical across train-only / evaluate phases.
    config = configuration(args, plan)
    output = args.output_root / args.tag
    manifest_path = output / "suite_manifest.json"
    saved = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if saved and saved["configuration"] != config:
        raise RuntimeError("Code, data, common weights or recipe changed; use a new --tag")
    jobs = saved["jobs"] if saved else [choose_job(args, arm) for arm in args.arms]
    for i, job in enumerate(jobs):
        if training_status(args, job) == "partial":
            jobs[i] = choose_job(args, job["arm"])
    if args.dry_run:
        print(f"Common start: {args.init_backbone}\nOutput: {output}\nPhase: {args.phase}")
        print("All arms: final L1 only, fixed soft cutoff0.12, Decoder+Latent+frequency, effective batch8.")
        for job in jobs:
            state = training_status(args, job)
            print(f"{job['arm']}: {state}")
            if state != "complete":
                print(shlex.join(train_command(args, job, state == "resume")))
        print(f"Test cap={args.max_test_images or 'full'}, random seed={SAMPLE_SEED}; PNGs and paired reports.")
        print("Dry run wrote nothing and started no jobs.")
        return
    reject_active_jobs()
    (ROOT / "experiment_results").mkdir(exist_ok=True)
    with (ROOT / "experiment_results/.frequency_validation_suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(manifest_path, dict(configuration=config, jobs=jobs))
        if args.phase in {"all", "train"}:
            for job in jobs:
                state = training_status(args, job)
                if state != "complete":
                    command = train_command(args, job, state == "resume")
                    print(shlex.join(command), flush=True)
                    subprocess.run(command, cwd=ROOT, check=True)
                    if training_status(args, job) != "complete":
                        raise RuntimeError(f"Training did not complete: {job['arm']}")
                reports(output, jobs, {})
        if args.phase == "train":
            return
        roots = prepare_samples(args, output, plan)
        models = [dict(id="initial", variant=initial_variant(args.init_backbone), checkpoint=args.init_backbone)]
        for job in jobs:
            if training_status(args, job) != "complete":
                if args.phase == "report":
                    continue
                raise RuntimeError(f"Complete training first: {job['arm']}")
            models.append(dict(id=job["arm"], variant=VARIANTS[job["arm"]], checkpoint=best_checkpoint(job)))
        records = {model["id"]: {} for model in models}
        for dataset in DATASETS:
            if dataset[1] not in args.tasks:
                continue
            for model in models:
                parsed, command = evaluation_args(model, dataset, output, roots)
                directory = parsed.output_root / model["variant"] / parsed.result_name
                rows = read_piece(directory, parsed, dataset)
                if rows is None and args.phase != "report":
                    print(shlex.join(command), flush=True)
                    try:
                        subprocess.run(command, cwd=ROOT, check=True)
                    finally:
                        reports(output, jobs, records)
                    rows = read_piece(directory, parsed, dataset)
                    if rows is None:
                        raise RuntimeError(f"Incomplete test condition: {directory}")
                if rows is not None:
                    records[model["id"]][dataset[0]] = rows
                    reports(output, jobs, records)
                    print(f"Updated {model['id']} / {dataset[0]}: {len(rows)} images", flush=True)
        if args.phase != "report":
            atomic_json(output / "test_complete.json", dict(status="complete", models=len(models),
                                                           tasks=args.tasks, sample_seed=SAMPLE_SEED))


def main():
    os.chdir(ROOT)
    run(parser().parse_args())


if __name__ == "__main__":
    main()
