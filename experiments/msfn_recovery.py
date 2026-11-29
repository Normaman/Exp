"""Offline restoration training from the preserved single-scale fitted initialization.

Default: fitted SINGLE only, 30 restoration epochs, decoder+latent+frequency
unfrozen. Optional matched control/random arms use the same restoration recipe.
Fitting Adam is NOT resumed: this is a new L1 recovery objective/optimizer.
Rerunning this launcher resumes recovery Adam/scheduler/epoch-addressed sampling.
No additional branches, expert routing, feature distillation or automatic tests.
"""

import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import shlex
import subprocess

import yaml

from experiments.official_msfn import run as study
from experiments.official_msfn.model import AdaIR
from experiments.msfn_initialization_audit import model_state, write_csv
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = dict(fitted="cart_ablation_official_msfn_single",
                random="cart_ablation_official_msfn_single", control="cart_ablation_official_msfn_control")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--tag", default="single-fit12-recovery-v1")
    result.add_argument("--arms", nargs="+", choices=tuple(VARIANTS), default=["fitted"])
    result.add_argument("--epochs", type=int, default=30)
    result.add_argument("--phase", choices=("train", "report"), default="train")
    result.add_argument("--init-fitted", type=Path, default=Path(
        "experiment_results/msfn_transfer/msfn-single-fit-v2-max12/single/best_init.ckpt"))
    result.add_argument("--init-official", type=Path, default=Path("ckpt/adair5d.ckpt"))
    result.add_argument("--output-root", type=Path, default=Path("experiment_results/msfn_recovery"))
    result.add_argument("--batch-size", type=int, choices=(1, 2), default=2)
    result.add_argument("--lr", type=float, default=5e-6, help="Peak pretrained frequency LR")
    result.add_argument("--backbone-lr", type=float, default=2e-6)
    result.add_argument("--replacement-lr", type=float, default=5e-5)
    result.add_argument("--sampling-strategy", choices=("original_profile", "uniform_restoration"), default="original_profile")
    result.add_argument("--warmup-updates", type=int, default=384)
    result.add_argument("--lr-start-factor", type=float, default=.1)
    result.add_argument("--lr-min-factor", type=float, default=.1)
    result.add_argument("--dry-run", action="store_true")
    return result


def initialization(args, arm):
    return args.init_fitted if arm == "fitted" else args.init_official


def train_command(args, job, resume=False):
    base_job = dict(arm="control" if job["arm"] == "control" else "single", run_name=job["run_name"])
    command = study.train_command(args, base_job, resume=resume)
    if not resume:
        command[command.index("--init-backbone") + 1] = str(initialization(args, job["arm"]))
    return command


def fitted_provenance(args):
    import torch
    source = args.init_fitted.parent
    completion = json.loads((source / "complete.json").read_text())
    recipe = json.loads((source / "recipe.json").read_text())
    digest = file_digest(args.init_fitted)
    if (completion.get("status") != "complete" or not completion.get("only_replacement_ffns_updated")
            or digest != completion.get("initialization_sha256") or recipe.get("arm") != "single"
            or recipe.get("official_sha256") != file_digest(args.init_official)):
        raise RuntimeError("Fitted initialization provenance mismatch")
    payload = torch.load(args.init_fitted, map_location="cpu", weights_only=False, mmap=True)
    if (payload.get("transfer", {}).get("fit_epoch") != completion["selected_fit_epoch"]
            or not payload["transfer"].get("initialization_only")):
        raise RuntimeError("Expected a fitting initialization, NOT a restoration resume checkpoint")
    model = AdaIR(configuration="official_msfn_single")
    state = model_state(args.init_fitted)
    model.load_state_dict(state, strict=True)
    original = model_state(args.init_official)
    if any(not torch.equal(value, state[name]) for name, value in original.items()
           if not name.startswith(model.replacement_prefixes)):
        raise RuntimeError("Fitting altered parameters outside the replacement FFNs")
    return dict(path=str(args.init_fitted), sha256=digest, fit_epoch=completion["selected_fit_epoch"],
                fit_updates=completion["fit_updates"], recipe_sha256=file_digest(source / "recipe.json"))


def training_status(args, job):
    directory = ROOT / "experiment_checkpoints" / job["run_name"]
    logs = ROOT / "experiment_logs" / job["run_name"]
    last, complete = directory / "last.ckpt", directory / "training_complete.json"
    if not last.exists():
        if complete.exists():
            raise RuntimeError("Completion marker without last checkpoint")
        return "partial" if directory.exists() or logs.exists() else "new"
    paths = sorted(logs.glob("version_*/hparams.yaml"))
    if not paths:
        raise RuntimeError("Missing recovery training metadata")
    expected = dict(model_variant=VARIANTS[job["arm"]], max_epochs=args.epochs,
        learning_rate=args.lr, cart_backbone_learning_rate=args.backbone_lr,
        new_module_learning_rate=args.replacement_lr, cart_backbone_scope="decoder_latent",
        cart_train_scope="frequency", loss="final_L1_only", sampling_strategy=args.sampling_strategy,
        updates_per_epoch=384, warmup_updates=args.warmup_updates,
        lr_start_factor=args.lr_start_factor, lr_min_factor=args.lr_min_factor)
    for path in paths:
        actual = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        for key, value in expected.items():
            try:
                matches = (math.isclose(float(actual[key]), value, rel_tol=1e-8, abs_tol=1e-12)
                           if isinstance(value, (float, int)) else actual[key] == value)
            except (KeyError, TypeError, ValueError):
                matches = False
            if not matches:
                raise RuntimeError(f"Changed recovery recipe: {path}, {key}")
        for key, expected_path in (("reference_backbone", args.init_official),
                                   ("init_backbone", initialization(args, job["arm"]))):
            recorded = actual.get(key)
            if key == "init_backbone" and recorded in (None, "null"):
                continue  # A resumed epoch restores weights from its full checkpoint.
            parsed = Path(*recorded) if isinstance(recorded, list) else Path(recorded or "MISSING")
            if (ROOT / parsed).resolve() != expected_path.resolve():
                raise RuntimeError(f"Changed recovery weight source: {key}")
    if complete.exists():
        marker = json.loads(complete.read_text())
        if (marker.get("status") != "complete" or marker.get("completed_epochs") != args.epochs
                or marker.get("requested_epochs") != args.epochs or marker.get("global_step") != args.epochs*384
                or marker.get("checkpoint_policy") != "compact"):
            raise RuntimeError("Invalid recovery completion marker")
        study.best_checkpoint(job)
        return "complete"
    return "resume"


def choose_job(args, arm):
    for attempt in range(100):
        suffix = f"-retry{attempt}" if attempt else ""
        job = dict(arm=arm, run_name=f"msfn-recovery-{args.tag}-{arm}-{args.epochs}-seed20261013{suffix}")
        if training_status(args, job) != "partial":
            return job
    raise RuntimeError("Too many first-epoch interruptions")


def reports(args, output, jobs):
    rows, choices = [], []
    for job in jobs:
        for path in sorted((ROOT / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv")):
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("val_score"):
                        rows.append(dict(arm=job["arm"], epoch_completed=int(float(row["epoch"]))+1,
                            **{k: row.get(k, "") for k in ("val_score", "val_delta_psnr_denoise",
                            "val_delta_psnr_derain", "val_delta_psnr_dehaze", "val_delta_psnr_deblur", "val_delta_psnr_enhance")}))
        best = study.validation_best(job)
        selected = bool(best and float(best["val_score"]) > 0 and float(best["val_haze_feasible"]) == 1)
        choices.append(dict(arm=job["arm"], status=training_status(args, job),
            selected="trained" if selected else "official", trained_score=float(best["val_score"]) if best else None,
            trained_epoch=int(float(best["epoch"]))+1 if best else None,
            selected_checkpoint=str(study.best_checkpoint(job) if selected else args.init_official)))
    write_csv(output / "validation_history.csv", rows)
    atomic_json(output / "selection.json", dict(choices=choices, initial_official_score=0,
        note="Validation selects; no automatic test run. Fitting initialization remains untouched.",
        budget_note="Fitted arm has extra fitting compute; equal restoration budgets are not equal total compute."))


def run(args):
    if (not args.tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.tag)
            or args.epochs < 3 or len(args.arms) != len(set(args.arms))
            or any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.backbone_lr, args.replacement_lr))):
        raise ValueError("Invalid recovery recipe")
    from experiments.official_msfn.train import lr_factor
    lr_factor(0, args.epochs*384, args.warmup_updates, args.lr_start_factor, args.lr_min_factor)
    for key in ("init_fitted", "init_official", "output_root"):
        setattr(args, key, getattr(args, key).resolve())
    fitted = fitted_provenance(args) if "fitted" in args.arms else None
    sources = [Path(__file__), ROOT / "scripts/run_msfn_recovery.sh",
        *sorted((ROOT / "experiments/official_msfn").glob("*.py")),
        ROOT / "experiments/rgb_msfn/operators.py", *sorted((ROOT / "utils").glob("*.py")),
        *sorted((ROOT / "net").glob("*.py")), ROOT / "train_experiment.py"]
    configuration = dict(version=1, arms=args.arms, seed=20261013, epochs=args.epochs,
        sampling_strategy=args.sampling_strategy, batch_size=args.batch_size, accumulation=8//args.batch_size,
        samples_per_epoch=3072, updates_per_epoch=384, patch_size=192, precision="16-mixed",
        learning_rate=args.lr, backbone_lr=args.backbone_lr, replacement_lr=args.replacement_lr,
        warmup_updates=args.warmup_updates, lr_start_factor=args.lr_start_factor, lr_min_factor=args.lr_min_factor,
        freeze_scope="decoder_latent+frequency", loss="final_L1_only", fitted=fitted,
        official=dict(path=str(args.init_official), sha256=file_digest(args.init_official)),
        source_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in sources]),
        lists_sha256=protocol_digest([(str(p), file_digest(p)) for p in sorted(
            (ROOT / "data_reduced/lists").glob("*/*.txt"))]))
    output = args.output_root / args.tag
    manifest = output / "recovery_manifest.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    if saved and saved["configuration"] != configuration:
        raise RuntimeError("Recovery configuration/source/data changed; use a new --tag")
    jobs = saved["jobs"] if saved else [choose_job(args, arm) for arm in args.arms]
    jobs = [choose_job(args, j["arm"]) if training_status(args, j) == "partial" else j for j in jobs]
    if args.dry_run:
        print(f"RECOVERY ONLY; arms={args.arms}; {args.epochs} restoration epochs; L1 against GT.")
        print(f"1536 batches/epoch at batch2; 384 updates/epoch; total={384*args.epochs} optimizer updates.")
        print(f"Peak LR: backbone={args.backbone_lr}, frequency={args.lr}, FFNs={args.replacement_lr}; "
              f"warmup={args.warmup_updates}, start/floor={args.lr_start_factor}/{args.lr_min_factor}")
        print("Decoder+latent+frequency UNFROZEN; no RGB/experts/feature-fitting loss.")
        print("Fitted weights are initialization ONLY; start fresh recovery Adam, not the fitting optimizer.")
        for job in jobs:
            state = training_status(args, job)
            print(f"[{job['arm']}] {state}: {shlex.join(train_command(args, job, resume=state == 'resume'))}")
        print(f"Output: {output}; source fitting weights preserved; no writes/training/tests.")
        return
    if args.phase == "train":
        study.ensure_gpu_idle()
        # The shared guard predates standalone fitting scripts.
        import os
        for proc in Path("/proc").iterdir():
            if proc.name.isdigit() and int(proc.name) != os.getpid():
                try:
                    argv = (proc / "cmdline").read_bytes().decode().split("\0")
                    if argv and "python" in argv[0] and any(m in argv for m in
                            ("experiments.msfn_transfer", "experiments.msfn_transfer_single")):
                        raise RuntimeError("Fitting is active; no process was stopped")
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    pass
    output.mkdir(parents=True, exist_ok=True)
    with (output / "suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(manifest, dict(configuration=configuration, jobs=jobs))
        if args.phase == "train":
            for job in jobs:
                state = training_status(args, job)
                if state != "complete":
                    study.ensure_gpu_idle()
                    command = train_command(args, job, resume=state == "resume")
                    print(shlex.join(command), flush=True)
                    subprocess.run(command, cwd=ROOT, check=True)
                    if training_status(args, job) != "complete":
                        raise RuntimeError("Recovery training stopped before requested completion")
                reports(args, output, jobs)
        else:
            reports(args, output, jobs)


if __name__ == "__main__":
    run(parser().parse_args())
