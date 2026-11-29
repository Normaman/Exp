"""Offline, FFN-only function fitting before deciding on restoration training.

Teacher = official weights + the shared fixed-soft-band correction, NOT RGB.
Only training-split teacher FFN input/output pairs enter the fitting loss.
Validation compares both local fidelity and native full-network restoration.
No permanent branches, experts, reconstruction fine-tuning or test-set selection.
"""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.msfn_initialization_audit import capture_forward, model_state, select_indices, write_csv
from experiments.official_msfn.data import EpochDataset
from experiments.official_msfn.model import AdaIR
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]


def freeze_for_fitting(student, teacher):
    if student.msfn_arm not in {"single", "multi"}:
        raise ValueError("Only replacement arms need fitting")
    teacher.eval().requires_grad_(False)
    student.eval().requires_grad_(False)
    parameters = []
    for name, parameter in student.named_parameters():
        if student.is_adapter_parameter(name):
            parameter.requires_grad_(True)
            parameters.append(parameter)
    if not parameters:
        raise ValueError("No replacement FFN parameters")
    return parameters


def per_image_nmse(prediction, target):
    """Each image/block contributes equally; teacher energy prevents scale bias."""
    dims = tuple(range(1, target.ndim))
    error = (prediction.float() - target.float()).square().mean(dims)
    energy = target.float().square().mean(dims).clamp_min(1e-8)
    return error / energy


def local_loss(student, teacher_features):
    losses = []
    for index in student.replaced_indices:
        value = teacher_features[index, "ffn_input"]
        target = teacher_features[index, "ffn_output"]
        if value.requires_grad or target.requires_grad:
            raise ValueError("Teacher pairs must be detached")
        losses.append(per_image_nmse(student.refinement[index].ffn(value), target).mean())
    return torch.stack(losses).mean()


def ffn_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            if name.startswith(model.replacement_prefixes)}


def restore_ffns(model, state):
    if set(state) != set(ffn_state(model)):
        raise ValueError("Fitting checkpoint contains incomplete/extra FFN parameters")
    native = model.state_dict()
    native.update(state)
    model.load_state_dict(native, strict=True)


def atomic_torch(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def family_mean(rows, field):
    families = defaultdict(list)
    for row in rows:
        family = "denoise" if row["task"].startswith("denoise_") else row["task"]
        families[family].append(float(row[field]))
    return float(np.mean([np.mean(values) for values in families.values()]))


@torch.no_grad()
def validate(student, teacher, dataset, indices, device, autocast, epoch):
    from train_experiment import batch_ssim
    from utils.dataset_utils import TASK_NAMES
    groups = defaultdict(list)
    for index in indices:
        metadata, degraded, clean = dataset[index]
        image, clean = degraded[None].to(device), clean[None].to(device)
        with autocast():
            teacher_image, features = capture_forward(teacher, image)
            prediction = student(image)
            nmse = local_loss(student, features)
        psnr = lambda x: float(-10 * (x.float().clamp(0, 1) - clean).square().mean().clamp_min(1e-12).log10())
        groups[TASK_NAMES[int(metadata[1])]].append(dict(
            psnr_student=psnr(prediction), psnr_teacher=psnr(teacher_image),
            ssim_student=float(batch_ssim(prediction.float().clamp(0, 1), clean)[0]),
            ffn_nmse=float(nmse), native_teacher_mse=float((prediction.float() - teacher_image.float()).square().mean())))
    rows = []
    for task, records in sorted(groups.items()):
        values = {key: float(np.mean([r[key] for r in records])) for key in records[0]}
        rows.append(dict(epoch=epoch, task=task, count=len(records), **values,
                         delta_psnr=values["psnr_student"] - values["psnr_teacher"]))
    return rows


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--tag", default="msfn-function-fit-v1")
    result.add_argument("--output-root", type=Path, default=Path("experiment_results/msfn_transfer"))
    result.add_argument("--official", type=Path, default=Path("ckpt/adair5d.ckpt"))
    result.add_argument("--arms", nargs="+", choices=("single", "multi"), default=["single", "multi"])
    result.add_argument("--fit-epochs", type=int, default=3,
                        help="Bounded pilot budget, not a claim that fitting converges in three epochs")
    result.add_argument("--fit-lr", type=float, default=5e-5,
                        help="Constant LR, matching the previous replacement peak; pilot, not optimized")
    result.add_argument("--samples-per-epoch", type=int, default=3072)
    result.add_argument("--batch-size", type=int, default=2)
    result.add_argument("--accumulate", type=int, default=4)
    result.add_argument("--workers", type=int, default=2)
    result.add_argument("--max-val-per-task", type=int, default=20, help="0 uses the entire original holdout")
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    result.add_argument("--precision", choices=("16-mixed", "32"), default="16-mixed")
    result.add_argument("--dry-run", action="store_true")
    return result


def prepare_datasets(args):
    from train_experiment import build_parser
    from utils.dataset_utils import validation_group_key
    data_args = build_parser().parse_args([])
    data_args.seed, data_args.patch_size, data_args.validation_fraction = 20261013, 192, .1
    data_args.sampling_strategy, data_args.samples_per_epoch = "original_profile", args.samples_per_epoch
    data_args.dataset_split = "train"
    training = EpochDataset(data_args)
    validation_args = argparse.Namespace(**vars(data_args))
    validation_args.dataset_split = "validation"
    validation = EpochDataset(validation_args)
    train_groups = {(s["de_type"], validation_group_key(s)) for s in training.sample_ids}
    val_groups = {(s["de_type"], validation_group_key(s)) for s in validation.sample_ids}
    if train_groups & val_groups:
        raise RuntimeError("Scene leakage between fitting and validation")
    indices = select_indices(validation.sample_ids, list(range(7)), args.max_val_per_task, data_args.seed)
    sources = [Path(__file__), ROOT / "experiments/msfn_initialization_audit.py",
               *sorted((ROOT / "experiments/official_msfn").glob("*.py")),
               ROOT / "experiments/rgb_msfn/operators.py", *sorted((ROOT / "utils").glob("*.py")),
               *sorted((ROOT / "net").glob("*.py")), ROOT / "train_experiment.py"]
    recipe = {key: value for key, value in vars(args).items()
              if key not in {"tag", "output_root", "dry_run", "arms", "official"}}
    recipe.update(version=1, official=str(args.official.resolve()), official_sha256=file_digest(args.official),
        seed=20261013, patch_size=192, frequency="fixed_soft_cutoff_0.12", sampling="original_profile",
        fit_objective="per-image energy-normalized MSE of original GDFN outputs, mean of two blocks",
        selection="smallest family-balanced native output MSE to the frozen teacher; epoch0 is a candidate",
        validation="checkpoint-selection holdout, NOT independent test", scene_overlap=0,
        source_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in sources]),
        lists_sha256=protocol_digest([(str(p), file_digest(p)) for p in sorted(
            (ROOT / "data_reduced/lists").glob("*/*.txt"))]),
        train_ids=sorted((int(s["de_type"]), str(s["clean_id"])) for s in training.sample_ids),
        validation_ids=[(int(validation.sample_ids[i]["de_type"]), str(validation.sample_ids[i]["clean_id"]))
                        for i in indices])
    return training, validation, indices, recipe


def fit_arm(args, arm, training, validation, indices, recipe):
    directory = args.output_root / args.tag / arm
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "recipe.json"
    # JSON normalizes tuples so immutable-recipe comparisons work on rerun.
    recipe = json.loads(json.dumps(dict(recipe, arm=arm)))
    if manifest.exists():
        if json.loads(manifest.read_text()) != recipe:
            raise RuntimeError("Fitting recipe/data/code changed; use a new --tag")
    elif any(directory.iterdir()):
        raise RuntimeError("Cannot adopt fitting files without provenance")
    else:
        atomic_json(manifest, recipe)
    if (directory / "complete.json").exists():
        completion = json.loads((directory / "complete.json").read_text())
        initialization = directory / "best_init.ckpt"
        if (completion.get("status") != "complete" or completion.get("fit_epochs") != args.fit_epochs
                or not initialization.is_file() or not (directory / "selection.json").is_file()
                or file_digest(initialization) != completion.get("initialization_sha256")):
            raise RuntimeError("Completed fitting artifact is missing or changed")
        print(f"[{arm}] complete; see {directory / 'selection.json'}", flush=True)
        return
    seed = recipe["seed"]
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    device = torch.device(args.device)
    teacher = AdaIR(configuration="official_msfn_control")
    teacher.load_state_dict(model_state(args.official), strict=False)
    torch.manual_seed(seed)
    student = AdaIR(configuration=f"official_msfn_{arm}")
    student.load_state_dict(model_state(args.official), strict=False)
    teacher, student = teacher.to(device), student.to(device)
    parameters = freeze_for_fitting(student, teacher)
    # Pure function approximation: no reconstruction loss or weight decay.
    optimizer = torch.optim.AdamW(parameters, lr=args.fit_lr, weight_decay=0.)
    scaler = torch.amp.GradScaler(device.type, enabled=args.precision == "16-mixed")
    autocast = lambda: (torch.autocast("cuda", dtype=torch.float16)
                        if args.precision == "16-mixed" else nullcontext())
    start, history, validation_rows, best_epoch, best_score, best_rows = 0, [], [], 0, math.inf, []
    best_ffns = None
    last_path = directory / "fit_last.pt"

    def export_best(epoch, score):
        atomic_torch(directory / "best_init.ckpt", dict(
            state_dict={"net." + n: v.detach().cpu() for n, v in student.state_dict().items()},
            hyper_parameters=dict(model_variant=f"cart_ablation_official_msfn_{arm}"),
            transfer=dict(recipe_sha256=protocol_digest(recipe), fit_epoch=epoch,
                          native_teacher_mse=score, initialization_only=True)))

    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["recipe_sha256"] != protocol_digest(recipe):
            raise RuntimeError("Fitting resume provenance mismatch")
        restore_ffns(student, saved["ffn_state"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["rng_cuda"], device)
        start, history, validation_rows = saved["epochs_completed"], saved["history"], saved["validation_rows"]
        best_epoch, best_score, best_rows = saved["best_epoch"], saved["best_score"], saved["best_rows"]
        best_ffns = saved["best_ffns"]
    else:
        initial = validate(student, teacher, validation, indices, device, autocast, 0)
        best_rows, best_score = initial, family_mean(initial, "native_teacher_mse")
        validation_rows.extend(initial)
        best_ffns = ffn_state(student)
        write_csv(directory / "validation.csv", validation_rows)
        print(f"[{arm}] random initialization: native teacher MSE={best_score:.7g}, "
              f"FFN NMSE={family_mean(initial, 'ffn_nmse'):.5f}", flush=True)
    loader = DataLoader(training, batch_size=args.batch_size, sampler=training.sampler,
        num_workers=args.workers, pin_memory=device.type == "cuda", drop_last=True,
        generator=torch.Generator().manual_seed(seed))
    updates_per_epoch = args.samples_per_epoch // (args.batch_size * args.accumulate)
    started = time.monotonic()
    for epoch in range(start, args.fit_epochs):
        training.sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        total_loss, batches = 0., 0
        for position, (_, degraded, _) in enumerate(loader):
            # GT is intentionally unused. Targets come only from the frozen teacher.
            image = degraded.to(device)
            with torch.no_grad(), autocast():
                _, features = capture_forward(teacher, image)
            with autocast():
                loss = local_loss(student, features)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite fitting loss")
            scaler.scale(loss / args.accumulate).backward()
            total_loss += float(loss.detach());batches += 1
            if (position + 1) % args.accumulate == 0:
                scaler.unscale_(optimizer)
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
                    raise RuntimeError("Missing/nonfinite replacement FFN gradients")
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            if (position + 1) % 128 == 0:
                print(f"[{arm}] fit {epoch+1}/{args.fit_epochs}, batch {position+1}/{len(loader)}, "
                      f"NMSE={total_loss/batches:.5f}", flush=True)
        rows = validate(student, teacher, validation, indices, device, autocast, epoch + 1)
        validation_rows.extend(rows)
        score = family_mean(rows, "native_teacher_mse")
        history.append(dict(epoch=epoch+1, train_ffn_nmse=total_loss/batches,
            val_ffn_nmse=family_mean(rows, "ffn_nmse"), val_native_teacher_mse=score,
            fit_updates=(epoch+1)*updates_per_epoch, fit_lr=args.fit_lr))
        if score < best_score:
            best_epoch, best_score, best_rows = epoch + 1, score, rows
            best_ffns = ffn_state(student)
        atomic_torch(last_path, dict(recipe_sha256=protocol_digest(recipe), epochs_completed=epoch+1,
            ffn_state=ffn_state(student), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
            rng_cpu=torch.get_rng_state(), rng_cuda=(torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
            history=history, validation_rows=validation_rows, best_epoch=best_epoch,
            best_score=best_score, best_rows=best_rows, best_ffns=best_ffns))
        write_csv(directory / "fit_history.csv", history)
        write_csv(directory / "validation.csv", validation_rows)
        print(f"[{arm}] epoch {epoch+1}: native teacher MSE={score:.7g}, best epoch={best_epoch}", flush=True)
    # Export only after fitting, from the best snapshot stored atomically with
    # fit_last. An interruption cannot leave best_init ahead of resume metadata.
    restore_ffns(student, best_ffns)
    export_best(best_epoch, best_score)
    initial = {r["task"]: r for r in validation_rows if r["epoch"] == 0}
    changes = [dict(task=r["task"], random_psnr=initial[r["task"]]["psnr_student"],
        selected_psnr=r["psnr_student"], teacher_psnr=r["psnr_teacher"],
        change_from_random=r["psnr_student"]-initial[r["task"]]["psnr_student"],
        remaining_gap_to_teacher=r["delta_psnr"],
        random_ffn_nmse=initial[r["task"]]["ffn_nmse"], selected_ffn_nmse=r["ffn_nmse"]) for r in best_rows]
    write_csv(directory / "before_after.csv", changes)
    atomic_json(directory / "selection.json", dict(arm=arm, selected_fit_epoch=best_epoch,
        selected_native_teacher_mse=best_score, initialization=str((directory / "best_init.ckpt").resolve()),
        note="Teacher-fidelity selection, not test selection. Feature fidelity is not proof of restoration benefit.",
        next_step="Review before_after.csv; NO automatic reconstruction training or test run.",
        budget_note="Fitting uses additional training data/teacher compute; subsequent equal-epoch training is NOT equal total compute."))
    atomic_json(directory / "complete.json", dict(status="complete", fit_epochs=args.fit_epochs,
        fit_updates=args.fit_epochs*updates_per_epoch, selected_fit_epoch=best_epoch,
        only_replacement_ffns_updated=True, reconstruction_training_started=False,
        initialization_sha256=file_digest(directory / "best_init.ckpt"),
        seconds_this_invocation=time.monotonic()-started))
    print(f"[{arm}] Reports: {directory / 'before_after.csv'}", flush=True)


def main():
    args = parser().parse_args()
    if (not args.tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.tag)
            or len(set(args.arms)) != len(args.arms) or args.fit_epochs < 1 or args.workers < 0
            or args.max_val_per_task < 0 or min(args.batch_size, args.accumulate, args.samples_per_epoch) < 1
            or args.samples_per_epoch % (args.batch_size * args.accumulate)
            or not math.isfinite(args.fit_lr) or args.fit_lr <= 0):
        raise ValueError("Invalid fitting configuration")
    if args.device == "cpu" and args.precision != "32":
        raise ValueError("CPU requires --precision 32")
    if args.dry_run:
        print(f"OFFLINE FUNCTION FIT ONLY: arms={args.arms}, budget ceiling={args.fit_epochs} epochs, "
              f"{args.samples_per_epoch // (args.batch_size * args.accumulate)} updates/epoch; "
              f"constant LR={args.fit_lr}; official={args.official}")
        print("Train split only; frozen fixed-soft-band teacher; ONLY replacement FFNs update.")
        print("Validate local NMSE AND native PSNR on all seven conditions; retain random init as a candidate.")
        print(f"Output: {args.output_root / args.tag}; no writes, no fitting, no restoration training.")
        return
    from experiments.official_msfn.run import ensure_gpu_idle
    ensure_gpu_idle()
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit() and int(proc.name) != os.getpid():
            try:
                argv = (proc / "cmdline").read_bytes().decode().split("\0")
                if argv and "python" in argv[0] and "experiments.msfn_transfer" in argv:
                    raise RuntimeError("Another FFN fitting process is active; no process was stopped")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    training, validation, indices, recipe = prepare_datasets(args)
    root = args.output_root / args.tag
    root.mkdir(parents=True, exist_ok=True)
    with (root / "suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in args.arms:
            fit_arm(args, arm, training, validation, indices, recipe)


if __name__ == "__main__":
    main()
