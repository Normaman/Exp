"""Single-scale continuation with validation stopping; never starts reconstruction training.

Inherit the completed three-epoch fit, including Adam/scaler/sampler epoch.
Keep teacher, loss, LR, examples, validation and parameter scope unchanged.
New reports live separately; the source experiment is read-only.
"""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments import msfn_transfer as base
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest


def task_metrics(rows):
    families = defaultdict(list)
    for row in rows:
        family = "denoise" if row["task"].startswith("denoise_") else row["task"]
        families[family].append(row)
    result = {}
    for family, records in families.items():
        for key in ("ffn_nmse", "native_teacher_mse"):
            result[family, key] = float(np.mean([float(r[key]) for r in records]))
    return result


def stopping_reason(rows, maximum, minimum=6, patience=3, relative=.01, regression=.02):
    epochs = sorted({int(row["epoch"]) for row in rows})
    epoch = epochs[-1]
    by_epoch = {e: [r for r in rows if int(r["epoch"]) == e] for e in epochs}
    if epoch >= minimum and len(epochs) >= patience + 1:
        window = epochs[-patience-1:]
        stats = [task_metrics(by_epoch[e]) for e in window]
        if any(set(s) != set(stats[0]) for s in stats):
            raise ValueError("Validation task inventory changed")
        # A task still improving prevents a global mean from ending fitting early.
        plateau = all((before[key] - after[key]) / max(abs(before[key]), 1e-12) < relative
                      for before, after in zip(stats[:-1], stats[1:]) for key in before)
        earlier = epochs[:-patience]
        best_prior = min(base.family_mean(by_epoch[e], "native_teacher_mse") for e in earlier)
        worsened = all(base.family_mean(by_epoch[e], "native_teacher_mse")
                       > best_prior * (1 + regression) for e in epochs[-patience:])
        if worsened:
            return "native_output_regression"
        if plateau:
            return "validation_plateau"
    return "budget_limit" if epoch >= maximum else None


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--source", type=Path,
        default=Path("experiment_results/msfn_transfer/msfn-function-fit-v1/single"))
    result.add_argument("--output-root", type=Path, default=Path("experiment_results/msfn_transfer"))
    result.add_argument("--tag", default="msfn-single-fit-v2-max12")
    result.add_argument("--max-epochs", type=int, default=12, help="Total, including the inherited 3 epochs")
    result.add_argument("--min-epochs", type=int, default=6)
    result.add_argument("--patience", type=int, default=3)
    result.add_argument("--min-relative-improvement", type=float, default=.01)
    result.add_argument("--regression-tolerance", type=float, default=.02)
    result.add_argument("--dry-run", action="store_true")
    return result


def load_source(args):
    source = args.source.resolve()
    recipe = json.loads((source / "recipe.json").read_text())
    completion = json.loads((source / "complete.json").read_text())
    if recipe["arm"] != "single" or completion["status"] != "complete":
        raise ValueError("A completed SINGLE-scale fitting source is required")
    if file_digest(source / "best_init.ckpt") != completion["initialization_sha256"]:
        raise RuntimeError("Source initialization changed")
    state = torch.load(source / "fit_last.pt", map_location="cpu", weights_only=False)
    if (state["recipe_sha256"] != protocol_digest(recipe)
            or state["epochs_completed"] != completion["fit_epochs"]
            or state["epochs_completed"] >= args.max_epochs):
        raise RuntimeError("Source checkpoint/provenance/budget mismatch")
    fit_args = base.parser().parse_args([])
    for name in vars(fit_args):
        if name in recipe:
            setattr(fit_args, name, recipe[name])
    fit_args.official = Path(recipe["official"])
    fit_args.arms, fit_args.fit_epochs = ["single"], args.max_epochs
    fit_args.tag, fit_args.output_root = args.tag, args.output_root
    lineage = dict(source=str(source), source_recipe_sha256=protocol_digest(recipe),
                   source_state_sha256=file_digest(source / "fit_last.pt"),
                   inherited_epochs=state["epochs_completed"])
    return recipe, state, fit_args, lineage


def continue_fit(args, fit_args, training, validation, indices, recipe, inherited):
    directory = args.output_root / args.tag / "single"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "recipe.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != recipe:
            raise RuntimeError("Continuation recipe changed; use a new --tag")
    elif any(directory.iterdir()):
        raise RuntimeError("Refusing existing files without provenance")
    else:
        atomic_json(manifest, recipe)
    if (directory / "complete.json").exists():
        complete = json.loads((directory / "complete.json").read_text())
        if (complete.get("status") != "complete" or not (directory / "selection.json").is_file()
                or file_digest(directory / "best_init.ckpt") != complete["initialization_sha256"]):
            raise RuntimeError("Completed continuation artifact changed")
        print(f"Already complete: {directory}", flush=True)
        return
    last = directory / "fit_last.pt"
    saved = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else inherited
    if last.exists() and saved["recipe_sha256"] != protocol_digest(recipe):
        raise RuntimeError("Continuation state provenance mismatch")
    device = torch.device(fit_args.device)
    torch.manual_seed(recipe["seed"])
    teacher = base.AdaIR(configuration="official_msfn_control")
    teacher.load_state_dict(base.model_state(fit_args.official), strict=False)
    torch.manual_seed(recipe["seed"])
    student = base.AdaIR(configuration="official_msfn_single")
    student.load_state_dict(base.model_state(fit_args.official), strict=False)
    teacher, student = teacher.to(device), student.to(device)
    parameters = base.freeze_for_fitting(student, teacher)
    optimizer = torch.optim.AdamW(parameters, lr=fit_args.fit_lr, weight_decay=0.)
    scaler = torch.amp.GradScaler(device.type, enabled=fit_args.precision == "16-mixed")
    base.restore_ffns(student, saved["ffn_state"])
    optimizer.load_state_dict(saved["optimizer"])
    scaler.load_state_dict(saved["scaler"])
    torch.set_rng_state(saved["rng_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["rng_cuda"], device)
    history, rows = list(saved["history"]), list(saved["validation_rows"])
    best_epoch, best_score = saved["best_epoch"], saved["best_score"]
    best_rows, best_ffns = saved["best_rows"], saved["best_ffns"]
    start = saved["epochs_completed"]
    reason = stopping_reason(rows, args.max_epochs, args.min_epochs, args.patience,
                             args.min_relative_improvement, args.regression_tolerance)
    autocast = lambda: (torch.autocast("cuda", dtype=torch.float16)
                        if fit_args.precision == "16-mixed" else nullcontext())
    loader = DataLoader(training, batch_size=fit_args.batch_size, sampler=training.sampler,
        num_workers=fit_args.workers, drop_last=True, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(recipe["seed"]))
    updates_per_epoch = fit_args.samples_per_epoch // (fit_args.batch_size * fit_args.accumulate)
    completed = start
    print(f"Continue SINGLE from epoch {start+1}; ceiling={args.max_epochs}, "
          f"constant LR={fit_args.fit_lr}; ONLY two FFNs train", flush=True)
    while reason is None and completed < args.max_epochs:
        epoch = completed
        training.sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        total, batches = 0., 0
        for position, (_, degraded, _) in enumerate(loader):
            image = degraded.to(device)
            with torch.no_grad(), autocast():
                _, features = base.capture_forward(teacher, image)
            with autocast():
                loss = base.local_loss(student, features)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite fitting loss")
            scaler.scale(loss / fit_args.accumulate).backward()
            total += float(loss.detach());batches += 1
            if (position + 1) % fit_args.accumulate == 0:
                scaler.unscale_(optimizer)
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
                    raise RuntimeError("Missing/nonfinite FFN gradients")
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            if (position + 1) % 128 == 0:
                print(f"[single] fit {epoch+1}/{args.max_epochs}, batch {position+1}/{len(loader)}, "
                      f"NMSE={total/batches:.5f}", flush=True)
        completed = epoch + 1
        current = base.validate(student, teacher, validation, indices, device, autocast, completed)
        if not all(math.isfinite(float(r[key])) for r in current for key in
                   ("ffn_nmse", "native_teacher_mse", "psnr_student", "psnr_teacher")):
            raise RuntimeError("Nonfinite validation metrics; previous completed epoch remains resumable")
        rows.extend(current)
        score = base.family_mean(current, "native_teacher_mse")
        history.append(dict(epoch=completed, train_ffn_nmse=total/batches,
            val_ffn_nmse=base.family_mean(current, "ffn_nmse"), val_native_teacher_mse=score,
            fit_updates=completed*updates_per_epoch, fit_lr=fit_args.fit_lr))
        if score < best_score:
            best_epoch, best_score, best_rows, best_ffns = completed, score, current, base.ffn_state(student)
        reason = stopping_reason(rows, args.max_epochs, args.min_epochs, args.patience,
                                 args.min_relative_improvement, args.regression_tolerance)
        base.atomic_torch(last, dict(recipe_sha256=protocol_digest(recipe), epochs_completed=completed,
            ffn_state=base.ffn_state(student), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
            rng_cpu=torch.get_rng_state(), rng_cuda=(torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
            history=history, validation_rows=rows, best_epoch=best_epoch, best_score=best_score,
            best_rows=best_rows, best_ffns=best_ffns, stop_reason=reason))
        base.write_csv(directory / "fit_history.csv", history)
        base.write_csv(directory / "validation.csv", rows)
        print(f"[single] epoch {completed}: FFN NMSE={base.family_mean(current, 'ffn_nmse'):.5f}, "
              f"native MSE={score:.7g}, stop={reason or 'continue'}", flush=True)
    base.restore_ffns(student, best_ffns)
    base.atomic_torch(directory / "best_init.ckpt", dict(
        state_dict={"net." + n: v.detach().cpu() for n, v in student.state_dict().items()},
        hyper_parameters=dict(model_variant="cart_ablation_official_msfn_single"),
        transfer=dict(recipe_sha256=protocol_digest(recipe), fit_epoch=best_epoch,
                      native_teacher_mse=best_score, initialization_only=True)))
    initial = {r["task"]: r for r in rows if int(r["epoch"]) == 0}
    base.write_csv(directory / "before_after.csv", [dict(task=r["task"],
        random_psnr=initial[r["task"]]["psnr_student"], selected_psnr=r["psnr_student"],
        teacher_psnr=r["psnr_teacher"], remaining_gap_to_teacher=r["delta_psnr"],
        random_ffn_nmse=initial[r["task"]]["ffn_nmse"], selected_ffn_nmse=r["ffn_nmse"]) for r in best_rows])
    atomic_json(directory / "selection.json", dict(selected_fit_epoch=best_epoch,
        selected_native_teacher_mse=best_score, stop_reason=reason,
        initialization=str((directory / "best_init.ckpt").resolve()),
        note="Best native teacher fidelity, NOT necessarily the final epoch or best restoration PSNR.",
        next_step="Review validation before restoration training; NO automatic fine-tuning or testing."))
    atomic_json(directory / "complete.json", dict(status="complete", fit_epochs=completed,
        max_fit_epochs=args.max_epochs, inherited_epochs=recipe["lineage"]["inherited_epochs"],
        additional_epochs=completed-recipe["lineage"]["inherited_epochs"], fit_updates=completed*updates_per_epoch,
        selected_fit_epoch=best_epoch, stop_reason=reason,
        converged_by_validation=reason == "validation_plateau", only_replacement_ffns_updated=True,
        reconstruction_training_started=False, initialization_sha256=file_digest(directory / "best_init.ckpt")))
    print(f"Finished at total epoch {completed}: {reason}; reports: {directory}", flush=True)


def main():
    args = parser().parse_args()
    if (not args.tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.tag)
            or args.min_epochs < 1 or args.max_epochs < args.min_epochs or args.patience < 1
            or not 0 < args.min_relative_improvement < 1 or not 0 < args.regression_tolerance < 1):
        raise ValueError("Invalid continuation policy")
    source_recipe, inherited, fit_args, lineage = load_source(args)
    if (args.output_root / args.tag / "single").resolve() == args.source.resolve():
        raise ValueError("Source is read-only; choose another tag")
    if args.dry_run:
        print(f"SINGLE ONLY; continue after {inherited['epochs_completed']} completed epochs; "
              f"at most {args.max_epochs-inherited['epochs_completed']} additional epochs.")
        print(f"Total min={args.min_epochs}, max={args.max_epochs}; patience={args.patience}; "
              f"relative plateau threshold={args.min_relative_improvement:.1%} for BOTH errors in ALL families.")
        print(f"Native-output regression guard={args.regression_tolerance:.1%}; LR={fit_args.fit_lr} unchanged.")
        print(f"Restore FFNs, Adam, scaler, RNG and epoch sampler; output={args.output_root / args.tag}.")
        print("No writes or fitting; source is read-only; no reconstruction training.")
        return
    from experiments.official_msfn.run import ensure_gpu_idle
    ensure_gpu_idle()
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit() and int(proc.name) != os.getpid():
            try:
                argv = (proc / "cmdline").read_bytes().decode().split("\0")
                if argv and "python" in argv[0] and any(m in argv for m in
                        ("experiments.msfn_transfer", "experiments.msfn_transfer_single")):
                    raise RuntimeError("Another fitting process is active; no process was stopped")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    training, validation, indices, checked = base.prepare_datasets(fit_args)
    checked = json.loads(json.dumps(dict(checked, arm="single")))
    if set(checked) != set(source_recipe) or any(
            checked[k] != source_recipe[k] for k in checked if k != "fit_epochs"):
        raise RuntimeError("Source code/data/fit settings changed; refusing an uncontrolled continuation")
    recipe = dict(checked, version=2, lineage=lineage, stopping_policy=dict(
        minimum=args.min_epochs, maximum=args.max_epochs, patience=args.patience,
        relative=args.min_relative_improvement, regression=args.regression_tolerance),
        continuation_source_sha256=file_digest(Path(__file__)))
    root = args.output_root / args.tag
    root.mkdir(parents=True, exist_ok=True)
    with (root / "suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        continue_fit(args, fit_args, training, validation, indices, recipe, inherited)


if __name__ == "__main__":
    main()
