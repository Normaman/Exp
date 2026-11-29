"""Resume-safe official-vs-frequency comparison; GoPro defaults to seeded random 100."""

import argparse
import csv
import fcntl
import json
import os
import random
from pathlib import Path
import subprocess
import sys

from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

SEED = 20261013
SCOPE = "decoder_latent"
ARM = "frequency"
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    p.add_argument("--output", type=Path, default=Path(
        "experiment_results/frequency_validation_suite/freq-expert-ablation1-ampfix/unified_test_seed20261020"))
    p.add_argument("--gopro-samples", type=int, default=100,
                   help="Number of deterministically sampled GoPro images; 0 evaluates all images.")
    p.add_argument("--sample-seed", type=int, default=20261020,
                   help="Fixed seed used to sample GoPro images (same subset for both models).")
    return p


def load_selection(root):
    from scripts.run_frequency_validation_suite import best_checkpoint
    base = root / "experiment_results/frequency_validation_suite/freq-expert-ablation1-ampfix"
    manifest = json.loads((base / "suite_manifest.json").read_text())
    job = next(j for j in manifest["jobs"] if j["scope"] == SCOPE and j["arm"] == ARM)
    checkpoint = best_checkpoint(root, job).resolve()
    metric_files = sorted((root / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv"))
    rows = []
    for path in metric_files:
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    validation = [row for row in rows if row.get("val_score")]
    if not validation:
        raise RuntimeError("Selected run has no completed validation epochs")
    best = max(validation, key=lambda r: float(r["val_score"]))
    if f"best-macro-{int(float(best['epoch'])):03d}-" not in checkpoint.name:
        raise RuntimeError("Best checkpoint and validation log disagree")
    return dict(scope=SCOPE, arm=ARM, run_name=job["run_name"], epoch=int(float(best["epoch"])),
                val_score=float(best["val_score"]), val_macro_delta_psnr=float(best["val_macro_delta_psnr"]),
                checkpoint=str(checkpoint), checkpoint_sha256=file_digest(checkpoint))


def protocol(root, args, selection, gopro_data_root):
    from evaluate_experiment import build_parser
    from utils.evaluation_progress import evaluation_protocol
    test_args = build_parser().parse_args([
        "--ckpt", str(root / "ckpt/adair5d.ckpt"), "--model-variant", "original_exact",
        "--data-root", str(args.data_root), "--output-root", str(args.output),
        "--tasks", "enhance", "denoise", "derain", "dehaze", "deblur", "--seed", "0",
        "--max-images", "0", "--save-images", "--resume-evaluation", "--tile-size", "256",
        "--tile-overlap", "32", "--tile-batch-size", "1", "--tile-tasks", "deblur"])
    gopro_args = build_parser().parse_args([
        "--ckpt", str(root / "ckpt/adair5d.ckpt"), "--model-variant", "original_exact",
        "--data-root", str(gopro_data_root), "--output-root", str(args.output),
        "--tasks", "deblur", "--seed", "0", "--max-images", "0",
        "--save-images", "--resume-evaluation", "--tile-size", "256",
        "--tile-overlap", "32", "--tile-batch-size", "1", "--tile-tasks", "deblur"])
    return dict(version=2, selection=selection,
                official_test=evaluation_protocol(test_args, "original_exact"),
                gopro_test=evaluation_protocol(gopro_args, "original_exact"),
                gopro_sample_count=args.gopro_samples, sample_seed=args.sample_seed,
                output_images=True, dataset_order=[d[0] for d in DATASETS],
                source_sha256=protocol_digest([(p.name, file_digest(p)) for p in
                    [Path(__file__), Path("scripts/run_frequency_validation_suite.py")]]))


def summary_path(output, model, dataset):
    variant = "original_exact" if model["id"] == "official" else "cart_ablation_frequency"
    return output / "evaluations" / variant / f"{model['id']}--{dataset[0]}" / "summary_metrics.csv"


def read_dataset(path, name):
    with path.open(newline="") as f:
        return next(row for row in csv.DictReader(f) if row["dataset"] == name)


def write_reports(output, models):
    from evaluate_experiment import write_csv
    metric_rows, pair_rows = [], []
    per_model = {}
    for model in models:
        per_model[model["id"]] = {}
        for dataset in DATASETS:
            path = summary_path(output, model, dataset)
            if not path.is_file():
                continue
            row = read_dataset(path, dataset[0])
            values = (float(row["psnr"]), float(row["ssim"]))
            per_model[model["id"]][dataset[0]] = values
            metric_rows.append(dict(model=model["id"], dataset=dataset[0], num_images=row["num_images"],
                                    psnr=row["psnr"], ssim=row["ssim"], checkpoint=model["checkpoint"]))
        records = per_model[model["id"]]
        noise = [records.get(f"denoise_bsd68_sigma{s}") for s in (15, 25, 50)]
        if all(noise):
            values = tuple(sum(x[i] for x in noise) / 3 for i in (0, 1))
            per_model[model["id"]]["denoise_family"] = values
            metric_rows.append(dict(model=model["id"], dataset="denoise_family", num_images=204,
                                    psnr=values[0], ssim=values[1], checkpoint=model["checkpoint"]))
        if all(name in records for name, *_ in DATASETS):
            values = tuple(sum(records[name][i] for name, *_ in DATASETS) / len(DATASETS) for i in (0, 1))
            per_model[model["id"]]["seven_condition_macro"] = values
            metric_rows.append(dict(model=model["id"], dataset="seven_condition_macro", num_images="",
                                    psnr=values[0], ssim=values[1], checkpoint=model["checkpoint"]))
        family_names = ("denoise_family", "enhance_lol", "derain_rain100l", "dehaze_sots", "deblur_gopro")
        if all(name in per_model[model["id"]] for name in family_names):
            values = tuple(sum(per_model[model["id"]][name][i] for name in family_names) / 5 for i in (0, 1))
            per_model[model["id"]]["five_family_macro"] = values
            metric_rows.append(dict(model=model["id"], dataset="five_family_macro", num_images="",
                                    psnr=values[0], ssim=values[1], checkpoint=model["checkpoint"]))
    left, right = per_model.get("selected", {}), per_model.get("official", {})
    for name in sorted(left.keys() & right.keys()):
        pair_rows.append(dict(comparison="selected_minus_official", dataset=name,
                              psnr_delta=left[name][0]-right[name][0], ssim_delta=left[name][1]-right[name][1]))
    write_csv(output / "test_metrics.csv", metric_rows,
              ["model", "dataset", "num_images", "psnr", "ssim", "checkpoint"])
    write_csv(output / "comparisons.csv", pair_rows,
              ["comparison", "dataset", "psnr_delta", "ssim_delta"])


def reject_active_jobs():
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or proc.name == str(os.getpid()):
            continue
        try:
            tokens = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(Path(token).name in {"train_experiment.py", "evaluate_experiment.py"}
               or token == "scripts.run_frequency_validation_suite" for token in tokens if token):
            raise RuntimeError(f"Another training/evaluation process is active (PID {proc.name})")


def prepare_gopro_data(args):
    """Create a reproducible symlink-only GoPro subset without touching source data."""
    from evaluate_experiment import image_paths
    source = args.data_root / "deblur/gopro"
    all_inputs = image_paths(source / "input")
    if not all_inputs:
        raise RuntimeError(f"Empty GoPro input directory: {source / 'input'}")
    count = args.gopro_samples or len(all_inputs)
    if count > len(all_inputs):
        raise RuntimeError(f"Requested {count} GoPro samples, found {len(all_inputs)}")
    if args.gopro_samples == 0:
        return args.data_root
    rng = random.Random(args.sample_seed)
    sampled = sorted(rng.sample(all_inputs, count), key=lambda path: path.name)
    subset_root = args.output / "sample_data"
    for folder in ("input", "target"):
        (subset_root / "deblur/gopro" / folder).mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "gopro_sample_manifest.json"
    entries = []
    for image in sampled:
        target = source / "target" / image.name
        if not target.is_file():
            raise FileNotFoundError(target)
        for folder, original in (("input", image), ("target", target)):
            link = subset_root / "deblur/gopro" / folder / original.name
            if link.is_symlink() and link.resolve() != original.resolve():
                raise RuntimeError(f"Unexpected existing sample symlink: {link}")
            if not link.exists():
                link.symlink_to(original.resolve())
        entries.append(dict(input=str(image.resolve()), target=str(target.resolve())))
    sample_manifest = dict(seed=args.sample_seed, num_images=count, samples=entries)
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != sample_manifest:
        raise RuntimeError(f"GoPro sample changed; preserve results and choose a new output: {manifest_path}")
    atomic_json(manifest_path, sample_manifest)
    return subset_root


def run(root, args):
    from evaluate_experiment import find_target, image_paths
    from scripts.run_frequency_validation_suite import (
        evaluation_arguments, evaluation_ready,
    )
    manifest = args.output / "test_manifest.json"
    if not manifest.exists() and args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Existing output has no matching manifest; choose another output directory")
    selection = load_selection(root)
    gopro_data_root = prepare_gopro_data(args)
    official = root / "ckpt/adair5d.ckpt"
    models = [dict(id="official", variant="original_exact", checkpoint=official),
              dict(id="selected", variant="cart_ablation_frequency", checkpoint=Path(selection["checkpoint"]))]
    config = protocol(root, args, selection, gopro_data_root)
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise RuntimeError("Checkpoint, protocol, or source changed; preserve results and select a new output")
    # Validate all pairs before writing results or starting a GPU job.
    for _, task, folder, _ in DATASETS:
        images = image_paths(args.data_root / folder)
        if not images:
            raise RuntimeError(f"Empty test dataset: {folder}")
        if task != "denoise":
            for image in images:
                find_target(task, image, (args.data_root / folder).parent / "target")
    atomic_json(manifest, config)
    from utils.evaluation_progress import atomic_json as write_json
    for dataset in DATASETS:
        for model in models:
            dataset_root = gopro_data_root if dataset[0] == "deblur_gopro" else args.data_root
            parsed, command = evaluation_arguments(root, args.output, model, dataset, dataset_root)
            if not evaluation_ready(parsed, model["variant"], dataset):
                print("EVAL " + " ".join(command), flush=True)
                subprocess.run(command, cwd=root, check=True)
                if not evaluation_ready(parsed, model["variant"], dataset):
                    raise RuntimeError(f"Incomplete test set: {model['id']} / {dataset[0]}")
            write_reports(args.output, models)
            print(f"COMPLETE {model['id']} / {dataset[0]}", flush=True)
    write_json(args.output / "test_complete.json", dict(status="complete", datasets=len(DATASETS), models=len(models)))
    print(f"Results and images: {args.output}", flush=True)


def main():
    args = parser().parse_args()
    if args.gopro_samples < 0:
        raise ValueError("--gopro-samples must be >= 0 (0 means full GoPro set)")
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    if not (root / "ckpt/adair5d.ckpt").is_file():
        raise FileNotFoundError(root / "ckpt/adair5d.ckpt")
    selection = load_selection(root)
    print(f"Selected: {selection}", flush=True)
    reject_active_jobs()
    lock = root / "experiment_results/.frequency_validation_suite.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another frequency evaluation queue holds the workspace lock") from exc
        run(root, args)


if __name__ == "__main__":
    main()
