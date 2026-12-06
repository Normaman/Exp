"""Bounded real-checkpoint validation audit and paired-copy Adam replay.

NEVER saves/changes a training checkpoint, history, CSV, LR or model selection.
Temporary model copies receive --updates Adam steps each solely to compare the
native and lean execution paths. Inference diagnostics use fixed holdout crops,
not official test images. Increased strengths are OOD sensitivity probes only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.coherent_band_recovery.training import datasets, identity, PairedSampler
from experiments.conditional_aflb.metrics import region_statistics
from experiments.local_band_transfer_v2.run import check_gpu_idle
from net.model_original import AdaIR as OriginalAdaIR
from train_experiment import batch_ssim, load_model_weights
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest
from .fast_runtime import install
from .model import AdaIR, optimizer_groups
from .resume_safe import SnapshotSampler
from .run import ROOT

MODES = ("native", "off", "no_recombination", "shuffle_mix", "uniform_mix",
         "no_compensation", "shuffle_encoder", "uniform_isa", "alpha_x4", "beta_x4")


def state_digest(net):
    h = hashlib.sha256()
    for name, value in net.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def select_samples(dataset, seed):
    result = []
    for task, limit in ((3, 20), (1, 20), (4, 10), (5, 10), (6, 10)):
        pool = [i for i, s in enumerate(dataset.base.sample_ids) if s["de_type"] == task]
        result.extend(sorted(random.Random(seed + task).sample(pool, min(limit, len(pool)))))
    return result


@contextmanager
def intervention(net, mode):
    originals = []
    try:
        net.set_intervention(mode if mode not in ("alpha_x4", "beta_x4") else "native")
        with torch.no_grad():
            for i in (1, 2, 3):
                fre = getattr(net, f"fre{i}")
                if mode == "alpha_x4" and fre.afrm is not None:
                    p = fre.afrm.alpha_logit; originals.append((p, p.detach().clone()))
                    p.copy_(torch.logit((p.sigmoid() * 4).clamp(1e-6, 1 - 1e-6)))
                if mode == "beta_x4" and fre.scb is not None:
                    p = fre.scb.beta; originals.append((p, p.detach().clone())); p.mul_(4)
        yield
    finally:
        with torch.no_grad():
            for p, value in originals:
                p.copy_(value)
        net.set_intervention("native")


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = saved["hyper_parameters"]["cfg"]
    if cfg["arm"] != "full" or saved.get("afr_fre_recipe_sha256") != identity(cfg):
        raise RuntimeError("Expected a complete full-arm AFR checkpoint/recipe")
    for name, digest in cfg["code_sha256"].items():
        if file_digest(ROOT / name) != digest:
            raise RuntimeError("Pinned implementation changed: " + name)
    for name, digest in cfg["lists_sha256"].items():
        if file_digest(Path(cfg["lists_root"]) / name) != digest:
            raise RuntimeError("Dataset lists changed")
    if file_digest(cfg["init_ckpt"]) != cfg["source_sha256"]:
        raise RuntimeError("Official weight changed")
    return saved, cfg


def model_from(saved, device):
    net = AdaIR().to(device)
    net.load_state_dict({k.removeprefix("net."): v for k, v in saved["state_dict"].items()}, strict=True)
    return net


def differences(a, b):
    pairs = list(zip(a, b))
    absolute = torch.stack([(x.detach().float() - y.detach().float()).abs().max() for x, y in pairs]).max()
    square = torch.stack([(x.detach().float() - y.detach().float()).square().sum() for x, y in pairs]).sum()
    energy = torch.stack([x.detach().float().square().sum() for x, y in pairs]).sum()
    return dict(max_abs=float(absolute), relative_l2=float((square / energy.clamp_min(1e-30)).sqrt()))


def training_replay(saved, cfg, training, device, updates):
    """Two disposable copies, same restored Adam states and exact real batches."""
    native, lean = [model_from(saved, device).train() for _ in range(2)]
    install(lean, "lean")
    before = state_digest(native)
    optimizers = [torch.optim.AdamW(optimizer_groups(net, cfg["backbone_lr"], cfg["new_lr"]),
        betas=(.9, .999), eps=1e-8, weight_decay=.01) for net in (native, lean)]
    for opt in optimizers:
        opt.load_state_dict(copy.deepcopy(saved["optimizer_states"][0]))
    restored_steps = sorted(set(float(s["step"]) for s in optimizers[0].state.values()))
    if restored_steps != [float(saved["global_step"])]:
        raise RuntimeError("Unexpected restored Adam counters")
    epoch = int(saved["epoch"]) + 1
    sampler = SnapshotSampler(training.base.sample_ids, cfg["samples_per_epoch"], cfg["seed"])
    sampler.set_epoch(epoch)
    loader = DataLoader(training, batch_size=cfg["batch_size"], sampler=sampler,
                        num_workers=0, drop_last=True)
    records, losses = [], []
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    for batch_index, (meta, image, target) in enumerate(loader):
        image, target = image.to(device), target.to(device)
        outputs, loss_values = [], []
        for net in (native, lean):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = net(image)
                loss = (output.float() - target.float()).abs().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite diagnostic L1")
            (loss / cfg["accumulate"]).backward()
            outputs.append(output.detach()); loss_values.append(float(loss.detach()))
            del output, loss
        losses.append(dict(batch=batch_index, native=loss_values[0], lean=loss_values[1],
                           output=differences(outputs[:1], outputs[1:])))
        if (batch_index + 1) % cfg["accumulate"] == 0:
            for net in (native, lean):
                if any(p.grad is None for p in net.parameters()):
                    raise RuntimeError("Missing diagnostic gradient")
            grad = differences([p.grad for p in native.parameters()], [p.grad for p in lean.parameters()])
            for opt in optimizers:
                opt.step()
            params = differences(list(native.parameters()), list(lean.parameters()))
            row = dict(update=len(records) + 1, gradient=grad, parameters=params)
            records.append(row); print("PAIRED REPLAY " + json.dumps(row), flush=True)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            if len(records) == updates:
                break
    result = dict(updates_per_disposable_copy=updates, production_checkpoint_updates=0,
        restored_checkpoint_step=int(saved["global_step"]), restored_Adam_steps=restored_steps,
        adam_step_after_replay_min=min(float(s["step"]) for s in optimizers[0].state.values()),
        correct_sampling_epoch=epoch, initial_state_sha256=before, batches=losses, updates=records,
        gradient_max_relative_l2=max(r["gradient"]["relative_l2"] for r in records),
        parameter_max_abs=max(r["parameters"]["max_abs"] for r in records),
        native_final_state_sha256=state_digest(native), lean_final_state_sha256=state_digest(lean))
    result["bitwise_identical_final_state"] = result["native_final_state_sha256"] == result["lean_final_state_sha256"]
    result["status"] = "passed" if result["gradient_max_relative_l2"] < 1e-5 and result["parameter_max_abs"] < 1e-6 else "different_requires_investigation"
    del native, lean, optimizers, outputs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def score(prediction, target, image, task):
    prediction = prediction.float().clamp(0, 1)
    mse = (prediction - target).square().mean().clamp_min(1e-12)
    return dict(psnr=float(-10 * mse.log10()), ssim=float(batch_ssim(prediction, target)[0]),
                regions=region_statistics(prediction, target, image, task))


def summarize(rows, seed):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[(row["task"], row["dataset_index"])][row["mode"]] = row
    summaries = defaultdict(list)
    for (task, index), modes in grouped.items():
        for mode, row in modes.items():
            summaries[(task, mode)].append((row, modes["native"]))
    result = []
    for (task, mode), pairs in sorted(summaries.items()):
        deltas = np.array([r["psnr"] - base["psnr"] for r, base in pairs])
        bootstrap = np.random.default_rng(seed).choice(deltas, size=(1000, len(deltas)), replace=True).mean(1)
        region_names = set().union(*(r["regions"] for r, base in pairs))
        regions = {}
        for name in sorted(region_names):
            valid = [(r["regions"][name], b["regions"][name]) for r, b in pairs
                     if name in r["regions"] and name in b["regions"]]
            if valid:
                means = [r["error_sum"] / r["images"] for r, b in valid]
                baseline = [b["error_sum"] / b["images"] for r, b in valid]
                regions[name] = dict(images=len(valid), mean_error=statistics.mean(means),
                    mean_delta_native=statistics.mean(x - y for x, y in zip(means, baseline)),
                    pixels=sum(r["pixels"] for r, b in valid))
        result.append(dict(task=task, mode=mode, images=len(pairs),
            mean_psnr=statistics.mean(r["psnr"] for r, base in pairs),
            mean_ssim=statistics.mean(r["ssim"] for r, base in pairs),
            mean_delta_native=float(deltas.mean()), delta_ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
            positive_count=int((deltas > 0).sum()), negative_count=int((deltas < 0).sum()),
            mean_output_change_rms=statistics.mean(r.get("output_change_rms", 0.) for r, base in pairs), regions=regions))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--last-ckpt", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--updates", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261203)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh diagnostic directory")
    if args.updates < 1:
        raise ValueError("Positive bounded replay steps required")
    check_gpu_idle() if args.device == "cuda" else None
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    saved, cfg = load_checkpoint(args.ckpt)
    fingerprints = {str(path): file_digest(path) for path in (args.ckpt, args.last_ckpt) if path}
    # Protect existing training outputs as well as the checkpoints.
    protected = [ROOT / "experiment_results/afr_fre" / cfg["tag"] / cfg["arm"] / n
                 for n in ("history.json", "configuration.json", "initial_metrics.json")]
    protected = {str(path): file_digest(path) for path in protected if path.exists()}
    training, validation = datasets(cfg)
    indices = select_samples(validation, args.seed)
    samples = [dict(dataset_index=i, task=TASK_NAMES[validation.base.sample_ids[i]["de_type"]],
                    image=str(validation.base.sample_ids[i]["clean_id"])) for i in indices]
    manifest = dict(checkpoints_sha256=fingerprints, training_recipe_sha256=identity(cfg),
        checkpoint_epoch=int(saved["epoch"]) + 1, checkpoint_global_step=int(saved["global_step"]),
        source_sha256=file_digest(__file__), seed=args.seed, samples=samples, modes=MODES,
        replay_updates_per_copy=args.updates, production_updates=0, inference_precision="FP32_no_TF32",
        validation_only=True, torch=str(torch.__version__), protected_training_outputs=protected)
    atomic_json(args.output / "manifest.json", manifest)
    started = time.monotonic()
    replay = training_replay(saved, cfg, training, device, args.updates)
    atomic_json(args.output / "replay.json", replay)
    if replay["status"] != "passed":
        print("WARNING: Native/lean updates differ; inspect replay.json before any further training", flush=True)
    net = model_from(saved, device).eval().requires_grad_(False)
    before = state_digest(net)
    reference = OriginalAdaIR().to(device).eval().requires_grad_(False)
    reference.load_state_dict(load_model_weights(Path(cfg["init_ckpt"])), strict=True)
    last = None
    if args.last_ckpt:
        last_saved, last_cfg = load_checkpoint(args.last_ckpt)
        if last_cfg != cfg:
            raise RuntimeError("Last/best recipes differ")
        last = model_from(last_saved, device).eval().requires_grad_(False)
    rows = []
    with torch.inference_mode():
        for pos, sample in enumerate(samples):
            _, x, y = validation[sample["dataset_index"]]
            x, y = x[None].to(device), y[None].to(device)
            native = net(x).float().clamp(0, 1)
            for mode in ("input", "official", "last_native", *MODES):
                if mode == "last_native" and last is None:
                    continue
                if mode == "input":
                    output = x
                elif mode == "official":
                    output = reference(x)
                elif mode == "last_native":
                    output = last(x)
                elif mode == "native":
                    output = native
                else:
                    with intervention(net, mode):
                        output = net(x)
                output = output.float().clamp(0, 1)
                row = dict(sample, mode=mode, **score(output, y, x, sample["task"]),
                           output_change_rms=float((output - native).square().mean().sqrt()))
                rows.append(row)
            atomic_json(args.output / "per_image.json", rows)
            atomic_json(args.output / "report.json", dict(status="running", samples_done=pos + 1,
                samples_total=len(samples), replay=replay["status"], summary=summarize(rows, args.seed)))
            print(f"INFERENCE AUDIT {pos + 1}/{len(samples)} {sample['task']}", flush=True)
    unchanged = before == state_digest(net)
    unchanged &= all(file_digest(Path(path)) == digest for path, digest in {**fingerprints, **protected}.items())
    if not unchanged:
        raise RuntimeError("Production files or audited state unexpectedly changed")
    report = dict(status="complete", samples_total=len(samples), replay=replay["status"],
        production_checkpoints_and_history_unchanged=True, elapsed_seconds=time.monotonic() - started,
        summary=summarize(rows, args.seed), limitations=[
            "Fixed holdout crops, NOT official test metrics; rain/noise20 each, other tasks10 each",
            "GT-defined region proxies, not semantic classification of texture/rain/noise",
            "All-three-scale interventions: sensitivity, NOT a trained or one-layer causal ablation",
            "alpha_x4/beta_x4 change inference distribution; cannot establish trained gains",
            "Off retains learned output skip gains and does not undo backbone adaptation"])
    atomic_json(args.output / "report.json", report)
    print("COMPLETE " + str(args.output / "report.json"), flush=True)


if __name__ == "__main__":
    main()
