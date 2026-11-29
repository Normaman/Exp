"""One offline command: matched frequency controls, unfreezing, experts, tests.

Dry-run is read-only. Normal execution is SERIAL, resumable and non-destructive.
No proposed LDT/Histoformer/Star operator is silently invented by this queue.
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

import yaml

from evaluate_experiment import build_parser as evaluation_parser, find_target, image_paths, summarize_rows, write_csv
from utils.evaluation_progress import atomic_json, evaluation_protocol, file_digest, load_progress, protocol_digest


SEED = 20261013
ARMS = ("original", "frequency_fixed", "frequency", "experts")
SCOPES = ("decoder", "decoder_latent")
DATASETS = (
    ("enhance_lol", "enhance", "enhance/lol/input", None),
    ("denoise_bsd68_sigma15", "denoise", "denoise/bsd68", 15),
    ("denoise_bsd68_sigma25", "denoise", "denoise/bsd68", 25),
    ("denoise_bsd68_sigma50", "denoise", "denoise/bsd68", 50),
    ("derain_rain100l", "derain", "derain/Rain100L/input", None),
    ("dehaze_sots", "dehaze", "dehaze/input", None),
    ("deblur_gopro", "deblur", "deblur/gopro/input", None),
)


def command_for_training(root, tag, scope, arm, resume=False):
    env = {**os.environ, "CART_ABLATION_TAG": tag, "CART_ABLATION_SCOPE": scope,
           "CART_SEED": str(SEED), "CART_PYTHON": sys.executable}
    arguments = ["bash", str(root / "scripts/run_frequency_expert_ablation.sh"), arm, "--dry-run"]
    if resume:
        arguments.append("--resume")
    result = subprocess.run(arguments, cwd=root, env=env, check=True, capture_output=True, text=True)
    return shlex.split(result.stdout.strip())


def expected_hparams(scope, arm):
    return dict(model_variant=f"cart_ablation_{arm}", max_epochs=15,
                init_backbone="ckpt/adair5d.ckpt", reference_backbone="ckpt/adair5d.ckpt",
                learning_rate=5e-6, new_module_learning_rate=1e-5,
                cart_backbone_learning_rate=2e-6, cart_backbone_scope=scope,
                cart_train_scope="frequency", sampling_strategy="uniform_restoration",
                warmup_epochs=2, warmup_start_lr=1e-6, cart_task_weight=0,
                cart_balance_weight=0, cart_num_experts=4,
                cart_dense_epochs=0, cart_router_temperature=1,
                cart_router_temperature_end=1,
                cart_router_noise_scale=.01 if arm == "experts" else 0,
                cart_noise_anneal_epochs=6 if arm == "experts" else 0,
                validation_regression_penalty=2)


def validate_training_metadata(root, job):
    logs = sorted((root / "experiment_logs" / job["run_name"]).glob("version_*/hparams.yaml"))
    if not logs:
        raise RuntimeError(f"Existing checkpoint/run has no hparams for verification: {job['run_name']}")
    actual = yaml.load(logs[0].read_text(), Loader=yaml.BaseLoader)
    for key, expected in expected_hparams(job["scope"], job["arm"]).items():
        value = actual.get(key)
        if key in {"init_backbone", "reference_backbone"}:
            if value is None or value == "null":
                matches = False
            else:
                source = Path(*value) if isinstance(value, list) else Path(value)
                matches = (root / source).resolve() == (root / expected).resolve()
        elif isinstance(expected, (float, int)):
            try:
                matches = math.isclose(float(value), expected, rel_tol=1e-8, abs_tol=1e-12)
            except (TypeError, ValueError):
                matches = False
        else:
            matches = value == expected
        if not matches:
            raise RuntimeError(f"Cannot reuse {job['run_name']}: {key}={value!r}, expected {expected!r}")


def training_status(root, job):
    directory = root / "experiment_checkpoints" / job["run_name"]
    marker = directory / "training_complete.json"
    if marker.is_file():
        validate_training_metadata(root, job)
        completion = json.loads(marker.read_text())
        if (completion.get("status") != "complete" or completion.get("completed_epochs") != 15
                or completion.get("requested_epochs") != 15 or completion.get("global_step") != 5760):
            raise RuntimeError(f"Unexpected completion/budget: {marker}")
        if len(list(directory.glob("best-macro-*.ckpt"))) != 1:
            raise RuntimeError(f"Expected exactly one validation-selected best checkpoint: {directory}")
        return "complete"
    if (directory / "last.ckpt").is_file():
        validate_training_metadata(root, job)
        return "resume"
    if directory.exists() or (root / "experiment_logs" / job["run_name"]).exists():
        return "unrecoverable_partial"
    return "new"


def select_job(root, tag, scope, arm):
    # An interrupted first epoch may have logs but NO checkpoint. Preserve it
    # and use a fresh name rather than overwrite or pretend it is resumable.
    for attempt in range(1000):
        run_tag = tag if attempt == 0 else f"{tag}-retry{attempt}"
        job = dict(arm=arm, scope=scope, tag=run_tag,
                   run_name=f"cart-{run_tag}-{scope}-{arm}-15-seed{SEED}")
        if training_status(root, job) != "unrecoverable_partial":
            return job
    raise RuntimeError("Too many unrecoverable attempts; inspect existing run folders.")


def best_checkpoint(root, job):
    matches = sorted((root / "experiment_checkpoints" / job["run_name"]).glob("best-macro-*.ckpt"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one best-macro checkpoint: {job['run_name']}")
    return matches[0]


def evaluation_arguments(root, output, model, dataset, data_root):
    name, task, _, sigma = dataset
    args = ["--ckpt", str(model["checkpoint"]), "--model-variant", model["variant"],
            "--data-root", str(data_root), "--output-root", str(output / "evaluations"),
            "--result-name", f"{model['id']}--{name}", "--tasks", task,
            "--seed", "0", "--max-images", "0", "--save-images", "--resume-evaluation",
            "--tile-size", "256", "--tile-overlap", "32", "--tile-batch-size", "1",
            "--tile-tasks", "deblur"]
    if sigma is not None:
        args.extend(("--denoise-sigmas", str(sigma)))
    return evaluation_parser().parse_args(args), [sys.executable, str(root / "evaluate_experiment.py"), *args]


def piece_directory(args, variant):
    return args.output_root / variant / args.result_name


def evaluation_ready(args, variant, dataset):
    directory = piece_directory(args, variant)
    if not directory.exists():
        return False
    protocol = evaluation_protocol(args, variant)
    rows, keys = load_progress(directory, protocol)
    expected = {(dataset[0], str(path)) for path in image_paths(args.data_root / dataset[2])}
    if not keys <= expected:
        raise RuntimeError(f"Unexpected saved image IDs: {directory}")
    if keys != expected:
        return False
    # Also repairs an interrupted final CSV/marker write after all PNGs/rows
    # were saved; never treats partial counts as a completed test dataset.
    write_csv(directory / "summary_metrics.csv", summarize_rows(rows), ["dataset", "num_images", "psnr", "ssim"])
    atomic_json(directory / "evaluation_complete.json",
                dict(protocol_sha256=protocol_digest(protocol), num_images=len(rows)))
    return True


def expanded_metrics(records):
    result = dict(records)
    noise = [records.get(f"denoise_bsd68_sigma{sigma}") for sigma in (15, 25, 50)]
    if all(noise):
        result["denoise_family"] = tuple(sum(value[index] for value in noise) / 3 for index in (0, 1))
    families = [result.get(name) for name in ("denoise_family", "enhance_lol", "derain_rain100l", "dehaze_sots", "deblur_gopro")]
    if all(families):
        result["five_family_macro"] = tuple(sum(value[index] for value in families) / 5 for index in (0, 1))
    return result


def suite_identity(root, args):
    # Freeze protocol/source/list provenance within this queue. Legacy A/B
    # reuse is checked against their saved hparams; historical image bytes
    # cannot be retroactively verified from those old checkpoints.
    argv = ["--ckpt", str(root / "ckpt/adair5d.ckpt"), "--model-variant", "original_exact",
            "--data-root", str(args.data_root), "--tasks", "enhance", "denoise", "derain", "dehaze", "deblur",
            "--seed", "0", "--save-images", "--tile-size", "256", "--tile-overlap", "32", "--tile-tasks", "deblur"]
    protocol = evaluation_protocol(evaluation_parser().parse_args(argv), "original_exact")
    sources = [root / "train_experiment.py", root / "utils/dataset_utils.py",
               root / "utils/cart_backbone_scope.py", root / "scripts/run_frequency_expert_ablation.sh",
               Path(__file__).resolve()]
    lists = sorted((root / "data_reduced/lists").rglob("*.txt"))
    return dict(test_protocol=protocol,
                training_source_sha256=protocol_digest([(p.name, file_digest(p)) for p in sources]),
                training_lists_sha256=protocol_digest([(str(p.relative_to(root)), file_digest(p)) for p in lists]))


def write_reports(root, output, models, jobs):
    raw, validation, metrics = [], [], {}
    for model in models:
        records = {}
        counts = {}
        for dataset in DATASETS:
            name = dataset[0]
            directory = output / "evaluations" / model["variant"] / f"{model['id']}--{name}"
            summary = directory / "summary_metrics.csv"
            if not (directory / "evaluation_complete.json").is_file() or not summary.is_file():
                continue
            with summary.open(newline="") as handle:
                row = next((r for r in csv.DictReader(handle) if r["dataset"] == name), None)
            if row:
                records[name] = (float(row["psnr"]), float(row["ssim"]))
                counts[name] = int(row["num_images"])
                raw.append(dict(model=model["id"], dataset=name, num_images=int(row["num_images"]),
                                psnr=row["psnr"], ssim=row["ssim"], checkpoint=str(model["checkpoint"])))
        metrics[model["id"]] = expanded_metrics(records)
        for name, values in metrics[model["id"]].items():
            if name not in records:
                count = sum(value for key, value in counts.items()
                            if name == "five_family_macro" or key.startswith("denoise_"))
                raw.append(dict(model=model["id"], dataset=name, num_images=count,
                                psnr=values[0], ssim=values[1], checkpoint=str(model["checkpoint"])))
    for job in jobs:
        candidates = []
        for path in (root / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv"):
            with path.open(newline="") as handle:
                candidates.extend(row for row in csv.DictReader(handle) if row.get("val_score"))
        if candidates:
            best = max(candidates, key=lambda row: float(row["val_score"]))
            validation.append(dict(model=f"{job['scope']}__{job['arm']}", run_name=job["run_name"],
                                   epoch=best["epoch"], val_score=best["val_score"],
                                   val_macro_delta_psnr=best["val_macro_delta_psnr"]))
    comparisons = []
    def compare(label, left, right):
        for name in sorted(metrics.get(left, {}).keys() & metrics.get(right, {}).keys()):
            a, b = metrics[left][name], metrics[right][name]
            comparisons.append(dict(comparison=label, dataset=name, psnr_delta=a[0]-b[0], ssim_delta=a[1]-b[1]))
    for scope in SCOPES:
        for label, left, right in (("frequency_minus_original", "frequency", "original"),
                                   ("fixed_minus_original", "frequency_fixed", "original"),
                                   ("learned_minus_fixed", "frequency", "frequency_fixed"),
                                   ("experts_minus_frequency", "experts", "frequency")):
            compare(f"{scope}__{label}", f"{scope}__{left}", f"{scope}__{right}")
    for arm in ARMS:
        compare(f"unfreezing_effect__{arm}", f"decoder_latent__{arm}", f"decoder__{arm}")
    for model in models:
        if model["id"] != "official":
            compare(f"{model['id']}__minus_official", model["id"], "official")
    ids = ("decoder_latent__frequency", "decoder_latent__original", "decoder__frequency", "decoder__original")
    if all(name in metrics for name in ids):
        for dataset in sorted(set.intersection(*(set(metrics[name]) for name in ids))):
            values = [metrics[name][dataset] for name in ids]
            comparisons.append(dict(comparison="scope_interaction__frequency_minus_original", dataset=dataset,
                                    psnr_delta=values[0][0]-values[1][0]-values[2][0]+values[3][0],
                                    ssim_delta=values[0][1]-values[1][1]-values[2][1]+values[3][1]))
    write_csv(output / "test_metrics.csv", raw, ["model", "dataset", "num_images", "psnr", "ssim", "checkpoint"])
    write_csv(output / "comparisons.csv", comparisons, ["comparison", "dataset", "psnr_delta", "ssim_delta"])
    write_csv(output / "validation_summary.csv", validation,
              ["model", "run_name", "epoch", "val_score", "val_macro_delta_psnr"])


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=os.environ.get("CART_ABLATION_TAG", "freq-expert-ablation1-ampfix"))
    parser.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    parser.add_argument("--output-root", type=Path, default=Path("experiment_results/frequency_validation_suite"))
    parser.add_argument("--scopes", nargs="+", choices=SCOPES, default=list(SCOPES))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run(args, root):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        raise ValueError("Tag must contain only letters, digits, underscores or hyphens")
    if os.environ.get("CART_SEED", str(SEED)) != str(SEED):
        raise ValueError("Keep CART_SEED=20261013 for the held-out split")
    if len(set(args.scopes)) != len(args.scopes) or len(set(args.arms)) != len(args.arms):
        raise ValueError("Duplicate scope/arm")
    output = args.output_root.resolve() / args.tag
    manifest_path = output / "suite_manifest.json"
    config = dict(version=1, tag=args.tag, scopes=args.scopes, arms=args.arms, seed=SEED,
                  checkpoint_policy="compact",
                  test_data_root=str(args.data_root.resolve()), provenance=suite_identity(root, args))
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["configuration"] != config:
            raise RuntimeError("Suite configuration changed; use a new --tag")
        jobs = manifest["jobs"]
    else:
        manifest = {}
        jobs = [select_job(root, args.tag, scope, arm) for scope in args.scopes for arm in args.arms]
    # Validate all existing runs before starting any expensive work.
    for job in jobs:
        status = training_status(root, job)
        if status == "unrecoverable_partial":
            # A newly interrupted first epoch in this suite cannot be resumed.
            replacement = select_job(root, args.tag, job["scope"], job["arm"])
            job.update(replacement)
            status = training_status(root, job)
        print(f"TRAIN {job['scope']}/{job['arm']}: {status} -> {job['run_name']}", flush=True)
    if args.dry_run:
        for job in jobs:
            status = training_status(root, job)
            if status != "complete":
                print(shlex.join(command_for_training(root, job["tag"], job["scope"], job["arm"], status == "resume")))
        print(f"EVAL: official + {len(jobs)} models; full LOL/noise15/25/50/Rain100L/SOTS/GoPro; PNGs; FP32; GoPro256/32.")
        print(f"REPORTS: {output}; dry-run wrote nothing and started no training/evaluation.")
        return
    official = root / "ckpt/adair5d.ckpt"
    if not official.is_file():
        raise FileNotFoundError(official)
    for _, task, folder, _ in DATASETS:
        images = image_paths(args.data_root / folder)
        if not images:
            raise RuntimeError(f"Empty test dataset: {folder}")
        if task != "denoise":
            for path in images:
                find_target(task, path, (args.data_root / folder).parent / "target")
    # Keep audited checkpoint-policy migrations and other provenance metadata
    # when continuing a paused queue; do not silently discard that history.
    atomic_json(manifest_path, {**manifest, "configuration": config, "jobs": jobs})
    models = [dict(id="official", variant="original_exact", checkpoint=official)]
    for job in jobs:
        status = training_status(root, job)
        if status != "complete":
            command = command_for_training(root, job["tag"], job["scope"], job["arm"], status == "resume")
            print("RUN " + shlex.join(command), flush=True)
            subprocess.run(command, cwd=root, check=True)
        if training_status(root, job) != "complete":
            raise RuntimeError(f"Training returned without a valid completion marker: {job['run_name']}")
        models.append(dict(id=f"{job['scope']}__{job['arm']}", variant=f"cart_ablation_{job['arm']}",
                           checkpoint=best_checkpoint(root, job)))
        write_reports(root, output, models, jobs)
    # Dataset-major ordering gives all methods' LOL/noise/rain comparisons
    # before the slow full GoPro tests. Each completed piece updates reports.
    for dataset in DATASETS:
        for model in models:
            parsed, command = evaluation_arguments(root, output, model, dataset, args.data_root)
            if not evaluation_ready(parsed, model["variant"], dataset):
                print("EVAL " + shlex.join(command), flush=True)
                subprocess.run(command, cwd=root, check=True)
                if not evaluation_ready(parsed, model["variant"], dataset):
                    raise RuntimeError("Evaluation returned with incomplete image counts")
            else:
                print(f"SKIP verified evaluation: {model['id']} / {dataset[0]}", flush=True)
            write_reports(root, output, models, jobs)
    atomic_json(output / "suite_complete.json", dict(status="complete", models=len(models), datasets=len(DATASETS)))
    print(f"Complete. PNGs/metrics/comparisons: {output}", flush=True)


def main():
    args = build_parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    if args.dry_run:
        run(args, root)
        return
    # One queue per workspace; never launch these laptop GPU jobs in parallel.
    for process in Path("/proc").iterdir():
        if not process.name.isdigit() or process.name == str(os.getpid()):
            continue
        try:
            tokens = (process / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(Path(token).name in {"train_experiment.py", "evaluate_experiment.py"} for token in tokens if token):
            raise RuntimeError(f"Another training/evaluation process is active (PID{process.name}); wait for it, do not run GPU jobs concurrently.")
    lock = root / "experiment_results/.frequency_validation_suite.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another frequency validation queue is already running") from None
        run(args, root)


if __name__ == "__main__":
    main()
