"""Offline single-layer DRSformer-inspired sparse channel-attention study.

Default phase=train, arm=tksa only. An optional dense arm is available, but the
already completed original continuation control is NOT retrained by default.
15 epochs x 3072 samples; batch2/accumulate4 = 1536 batches / 384 updates.
All arms initialize from official AdaIR and unfreeze decoder+latent+frequency.
Peak LR candidates: backbone2e-6 / frequency5e-6 / new5e-5. Warmup384 updates
from10%, then cosine to10%. The recipe is a pilot, not an optimized claim.
BF16 is shared across all arms. FP16 failed official-mask gradient preflight;
32-true is an alternative for the ENTIRE suite, with higher resource usage.
Sparse masking moves from dense-equivalent to full Top-k over the first 384
successful optimizer updates; this is a fixed schedule, not a learned zero gate.
Only last + one validation-best checkpoint are kept. Re-running resumes at an
epoch boundary or skips completed jobs. --dry-run prints plans without writes.

--phase evaluate always tests EVERY trained best, including failed candidates;
official fallback selection is recorded separately. Test order: LOL, noise,
rain, haze, blur. SOTS/GoPro use fixed random100 samples, PNG output is on.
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

from experiments.rgb_kba import run as common
from experiments.official_msfn.run import (ensure_gpu_idle, haze_sample, prepare_haze,
                                           paired_metrics)
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .model import ARMS
from .runtime import (FREQUENCY_DEFINITION, ROOT, VERSION, VARIANTS, setup,
                      source_digest, training_data_digest)

SEED = 20261013
SAMPLE_SEED = 20261020


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--tag", default="sparse-attention-v1-b2")
    result.add_argument("--phase", choices=("train", "evaluate", "report", "all"), default="train")
    result.add_argument("--arms", nargs="+", choices=ARMS, default=["tksa"])
    result.add_argument("--epochs", type=int, default=15)
    result.add_argument("--batch-size", type=int, choices=(1, 2), default=2)
    result.add_argument("--precision", choices=("bf16-mixed", "32-true"), default="bf16-mixed")
    result.add_argument("--lr", type=float, default=5e-6, help="Candidate pretrained frequency peak LR")
    result.add_argument("--backbone-lr", type=float, default=2e-6)
    result.add_argument("--new-module-lr", type=float, default=5e-5)
    result.add_argument("--sampling-strategy", choices=("original_profile", "uniform_restoration"),
                        default="original_profile")
    result.add_argument("--warmup-updates", type=int, default=384)
    result.add_argument("--sparse-warmup-updates", type=int, default=384)
    result.add_argument("--lr-start-factor", type=float, default=.1)
    result.add_argument("--lr-min-factor", type=float, default=.1)
    result.add_argument("--init-official", type=Path, default=Path("ckpt/adair5d.ckpt"))
    result.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    result.add_argument("--gopro-root", type=Path, default=common.OLD_TEST / "sample_data")
    result.add_argument("--gopro-manifest", type=Path, default=common.OLD_TEST / "gopro_sample_manifest.json")
    result.add_argument("--output-root", type=Path, default=Path("experiment_results/sparse_attention"))
    result.add_argument("--tasks", nargs="+", choices=("enhance", "denoise", "derain", "dehaze", "deblur"),
                        default=["enhance", "denoise", "derain", "dehaze", "deblur"])
    result.add_argument("--dry-run", action="store_true")
    return result


def train_command(args, job, resume=False):
    command = [sys.executable, "-m", "experiments.sparse_attention.train",
        "--model-variant", VARIANTS[job["arm"]], "--run-name", job["run_name"],
        "--reference-backbone", str(args.init_official), "--seed", str(SEED),
        "--epochs", str(args.epochs), "--samples-per-epoch", "3072",
        "--sampling-strategy", args.sampling_strategy, "--patch-size", "192",
        "--batch-size", str(args.batch_size), "--accumulate-grad-batches", str(8 // args.batch_size),
        "--num-workers", "2", "--precision", args.precision, "--deterministic", "warn",
        "--warmup-epochs", "0", "--warmup-start-lr", "0",
        "--warmup-updates", str(args.warmup_updates), "--lr-start-factor", str(args.lr_start_factor),
        "--sparse-warmup-updates", str(args.sparse_warmup_updates),
        "--lr-min-factor", str(args.lr_min_factor), "--lr", str(args.lr),
        "--new-module-lr", str(args.new_module_lr), "--cart-backbone-lr", str(args.backbone_lr),
        "--cart-backbone-scope", "decoder_latent", "--cart-train-scope", "frequency",
        "--cart-task-weight", "0", "--cart-balance-weight", "0",
        "--validation-fraction", "0.10", "--validation-batch-size", "1",
        "--validation-regression-penalty", "2", "--checkpoint-policy", "compact"]
    for key in ("study_fingerprint", "source_sha256", "training_data_sha256", "official_sha256"):
        command += ["--" + key.replace("_", "-"), getattr(args, key)]
    return command + (["--resume", str(ROOT / "experiment_checkpoints" / job["run_name"] / "last.ckpt")]
                      if resume else ["--init-backbone", str(args.init_official)])


def expected_hparams(args, job):
    return dict(model_variant=VARIANTS[job["arm"]], max_epochs=args.epochs,
        learning_rate=args.lr, new_module_learning_rate=args.new_module_lr,
        cart_backbone_learning_rate=args.backbone_lr, cart_backbone_scope="decoder_latent",
        cart_train_scope="frequency", sampling_strategy=args.sampling_strategy,
        warmup_epochs=0, warmup_start_lr=0, cart_task_weight=0, cart_balance_weight=0,
        haze_tolerance=.02, sparse_attention_version=VERSION, updates_per_epoch=384,
        warmup_updates=args.warmup_updates, lr_start_factor=args.lr_start_factor,
        sparse_warmup_updates=args.sparse_warmup_updates,
        lr_min_factor=args.lr_min_factor, loss="final_L1_only",
        frequency_definition=FREQUENCY_DEFINITION, data_stream_version=1,
        lr_schedule="groupwise_step_warmup_cosine",
        selection_rule="positive_noise_and_rain_haze_guard_then_focus_penalty",
        study_fingerprint=args.study_fingerprint,
        source_sha256=args.source_sha256, training_data_sha256=args.training_data_sha256,
        official_sha256=args.official_sha256, training_precision=args.precision)


def best_checkpoint(job):
    paths = list((ROOT / "experiment_checkpoints" / job["run_name"]).glob("best-macro-*.ckpt"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one trained best checkpoint: {job['run_name']}")
    return paths[0]


def recorded_path(value):
    """BaseLoader may represent pathlib YAML tags as a component list."""
    if value in (None, "null", "None", ""):
        return None
    if isinstance(value, list):
        if not value or not all(isinstance(part, str) for part in value):
            raise ValueError("Malformed serialized path")
        return Path(*value)
    if not isinstance(value, str):
        raise ValueError("Malformed serialized path")
    return Path(value)


def training_status(args, job):
    directory = ROOT / "experiment_checkpoints" / job["run_name"]
    logs = ROOT / "experiment_logs" / job["run_name"]
    last, complete = directory / "last.ckpt", directory / "training_complete.json"
    if last.exists() or complete.exists():
        paths = sorted(logs.glob("version_*/hparams.yaml"))
        if not paths:
            raise RuntimeError(f"Missing training metadata: {logs}")
        for path in paths:
            actual = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            for key, expected in expected_hparams(args, job).items():
                value = actual.get(key)
                try:
                    matches = (math.isclose(float(value), expected, rel_tol=1e-8, abs_tol=1e-12)
                               if isinstance(expected, (int, float)) else value == expected)
                except (TypeError, ValueError):
                    matches = False
                if not matches:
                    raise RuntimeError(f"Changed training configuration: {path}, {key}={value}")
            for key in ("init_backbone", "reference_backbone"):
                source = recorded_path(actual.get(key))
                if key == "init_backbone" and source is None:
                    continue  # Native continuation has no second initialization.
                if source is None or (ROOT / source).resolve() != args.init_official.resolve():
                    raise RuntimeError(f"Official source changed: {path}, {key}")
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


def choose_job(args, arm):
    for attempt in range(1000):
        suffix = f"-retry{attempt}" if attempt else ""
        job = dict(arm=arm, run_name=f"sparse-attention-{args.tag}-{arm}-{args.epochs}-seed{SEED}{suffix}")
        if training_status(args, job) != "partial":
            return job
    raise RuntimeError("Too many first-epoch interruptions")


def configuration(args):
    return dict(version=VERSION, arms=args.arms, seed=SEED, epochs=args.epochs,
        batch_size=args.batch_size, accumulation=8 // args.batch_size, samples_per_epoch=3072,
        updates_per_epoch=384, patch_size=192, precision=args.precision, deterministic="warn",
        num_workers=2, validation_fraction=.1, validation_batch_size=1,
        learning_rate=args.lr, backbone_lr=args.backbone_lr, new_module_lr=args.new_module_lr,
        sampling_strategy=args.sampling_strategy, warmup_updates=args.warmup_updates,
        sparse_warmup_updates=args.sparse_warmup_updates,
        lr_start_factor=args.lr_start_factor, lr_min_factor=args.lr_min_factor,
        backbone_scope="decoder_latent", frequency_scope="frequency",
        frequency_definition=FREQUENCY_DEFINITION, loss="final_L1_only", data_stream_version=1,
        target="decoder_level1.2.attn", init_official=str(args.init_official),
        official_sha256=file_digest(args.init_official), source_sha256=source_digest(),
        training_data_sha256=training_data_digest(),
        selection="BOTH denoise/rain >0 and haze >= official - 0.02dB, then focus minus regression penalty")


def validation_best(job):
    rows = []
    for path in sorted((ROOT / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv")):
        with path.open(newline="") as handle:
            rows.extend(row for row in csv.DictReader(handle) if row.get("val_score"))
    if any(not math.isfinite(float(row["val_score"])) for row in rows):
        raise RuntimeError(f"Nonfinite validation score: {job['run_name']}")
    return max(rows, key=lambda row: float(row["val_score"])) if rows else None


def selection(args, job):
    best = validation_best(job)
    accepted = bool(best and float(best["val_score"]) > 0 and float(best["val_haze_feasible"]) == 1
                    and float(best["val_focus_improved"]) == 1)
    return dict(arm=job["arm"], accepted=accepted, selected_model=job["arm"] if accepted else "official",
        selected_checkpoint=str(best_checkpoint(job)) if accepted else str(args.init_official),
        trained_best_score=float(best["val_score"]) if best else None,
        trained_best_epoch=int(float(best["epoch"])) if best else None,
        training_status=training_status(args, job),
        rule="Validation only: score>0, haze>=-0.02dB, BOTH denoise and rain >0; otherwise official.")


def reports(args, output, jobs, records):
    metrics, comparisons, validation = [], [], []
    for model, pieces in (records or {}).items():
        for dataset, rows in pieces.items():
            metrics.append(dict(model=model, dataset=dataset, num_images=len(rows),
                psnr=sum(float(r["psnr"]) for r in rows) / len(rows),
                ssim=sum(float(r["ssim"]) for r in rows) / len(rows)))
    pairs = [(arm, "official") for arm in args.arms]
    if "dense" in args.arms and "tksa" in args.arms:
        pairs.append(("tksa", "dense"))
    for left, right in pairs:
        for dataset in sorted((records or {}).get(left, {}).keys() & (records or {}).get(right, {}).keys()):
            comparisons.append(dict(comparison=f"{left}_minus_{right}", dataset=dataset,
                **paired_metrics(records[left][dataset], records[right][dataset])))
    fields = ["epoch", "val_score", "val_raw_score", "val_delta_psnr_denoise", "val_delta_psnr_derain",
              "val_delta_psnr_dehaze", "val_delta_psnr_deblur", "val_delta_psnr_enhance",
              "val_haze_feasible", "val_focus_improved", "val_joint_feasible"]
    for job in jobs:
        best = validation_best(job)
        if best:
            validation.append(dict(arm=job["arm"], **{k: best.get(k, "") for k in fields}))
    if records is not None:
        common.write_csv_atomic(output / "test_metrics.csv", metrics,
            ["model", "dataset", "num_images", "psnr", "ssim"])
        common.write_csv_atomic(output / "comparisons.csv", comparisons,
            ["comparison", "dataset", "num_images", "num_scenes", "psnr_delta", "ssim_delta",
             "wins", "losses", "ci95_low", "ci95_high"])
    common.write_csv_atomic(output / "validation_summary.csv", validation, ["arm", *fields])
    atomic_json(output / "selection.json", dict(choices=[selection(args, job) for job in jobs],
        note="All trained bests are evaluated even if rejected. Test values never choose weights."))


def evaluation_args(args, model, dataset, output):
    local = argparse.Namespace(**vars(args))
    if dataset[1] == "dehaze":
        local.data_root = output / "sample_data"
    parsed, command = common.evaluation_args(local, model, dataset, output)
    command[2] = "experiments.sparse_attention.evaluate"
    return parsed, command


def run(args):
    setup()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) or args.epochs < 3:
        raise ValueError("Use a simple tag and at least three epochs")
    if len(set(args.arms)) != len(args.arms) or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Duplicate arm/task")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.backbone_lr, args.new_module_lr)):
        raise ValueError("Learning rates must be finite/positive")
    from .train import lr_factor
    lr_factor(0, args.epochs * 384, args.warmup_updates, args.lr_start_factor, args.lr_min_factor)
    if not 0 <= args.sparse_warmup_updates <= 384:
        raise ValueError("Sparse warmup must finish by the first validation (0..384 updates)")
    for key in ("init_official", "data_root", "gopro_root", "gopro_manifest", "output_root"):
        setattr(args, key, getattr(args, key).resolve())
    config = configuration(args)
    args.study_fingerprint = protocol_digest(config)
    for key in ("source_sha256", "training_data_sha256", "official_sha256"):
        setattr(args, key, config[key])
    output = args.output_root / args.tag
    manifest = output / "suite_manifest.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    if saved and saved["configuration"] != config:
        raise RuntimeError("Study code/weights/data/recipe changed; use a new --tag")
    jobs = saved["jobs"] if saved else [choose_job(args, arm) for arm in args.arms]
    if args.phase in {"train", "all"}:
        jobs = [choose_job(args, job["arm"]) if training_status(args, job) == "partial" else job for job in jobs]
    if args.dry_run:
        print(f"Output: {output}\nPhase: {args.phase}; no writes")
        print(f"{3072 // args.batch_size} batches/epoch, effective batch8, 384 updates/epoch, {args.epochs} epochs")
        print("Official AdaIR; original integer frequency masks; GDFN retained; L1 only.")
        print(f"Shared training precision={args.precision}; FP16 excluded after gradient preflight.")
        print("Single attention: decoder_level1[2].attn; official weights load output-equivalent.")
        if args.sparse_warmup_updates == 0:
            print("WARNING: zero sparse warmup makes the first train forward fully sparse (not output-equivalent).")
        print(f"Full Top-k after {args.sparse_warmup_updates} real updates; no learned residual gate.")
        print("Original continued control is skipped unless --arms dense tksa is explicitly requested.")
        print(f"Candidate peak LRs: backbone={args.backbone_lr}, frequency={args.lr}, new={args.new_module_lr}")
        for job in jobs:
            state = training_status(args, job)
            print(f"[{job['arm']}] {state}")
            if args.phase in {"train", "all"} and state != "complete":
                print(shlex.join(train_command(args, job, resume=state == "resume")))
        print("Evaluation: every trained best + official; LOL15, BSD68x3, Rain100L100, SOTS/GoPro random100; PNGs.")
        return
    if args.phase != "report":
        ensure_gpu_idle()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(manifest, dict(configuration=config, jobs=jobs))
        if args.phase in {"train", "all"}:
            for job in jobs:
                state = training_status(args, job)
                if state != "complete":
                    command = train_command(args, job, resume=state == "resume")
                    print(shlex.join(command), flush=True)
                    ensure_gpu_idle()
                    subprocess.run(command, cwd=ROOT, check=True)
                    if training_status(args, job) != "complete":
                        raise RuntimeError(f"Training did not complete: {job['arm']}")
                reports(args, output, jobs, None)
        if args.phase == "train":
            print(f"Training queue complete. Next: bash scripts/run_sparse_attention_study.sh --tag {args.tag} --phase evaluate")
            return
        models = [dict(id="official", variant="original_exact", checkpoint=args.init_official)]
        for job in jobs:
            if training_status(args, job) == "complete":
                models.append(dict(id=job["arm"], variant=VARIANTS[job["arm"]], checkpoint=best_checkpoint(job)))
            elif args.phase != "report":
                raise RuntimeError(f"Train {job['arm']} before evaluating it")
        if "deblur" in args.tasks:
            common.validate_gopro(args)
        haze = haze_sample(args) if "dehaze" in args.tasks else None
        evaluation_config = dict(tasks=args.tasks, data_root=str(args.data_root),
            gopro_root=str(args.gopro_root), sample_seed=SAMPLE_SEED, haze_sample=haze,
            gopro_manifest_sha256=file_digest(args.gopro_manifest) if "deblur" in args.tasks else None)
        evaluation_manifest = output / "test_suite_manifest.json"
        if evaluation_manifest.exists() and json.loads(evaluation_manifest.read_text()) != evaluation_config:
            raise RuntimeError("Evaluation sampling/roots/tasks changed; preserve this protocol")
        if args.phase != "report":
            atomic_json(evaluation_manifest, evaluation_config)
            if haze is not None:
                prepare_haze(output, haze)
        records = {model["id"]: {} for model in models}
        for dataset in common.DATASETS:
            if dataset[1] not in args.tasks:
                continue
            if args.phase == "report" and dataset[1] == "dehaze" and not (output / "sample_data/dehaze/input").is_dir():
                continue
            for model in models:
                parsed, command = evaluation_args(args, model, dataset, output)
                directory = parsed.output_root / model["variant"] / parsed.result_name
                rows = common.read_piece(directory, parsed, dataset)
                if rows is None and args.phase != "report":
                    print(shlex.join(command), flush=True)
                    ensure_gpu_idle()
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
