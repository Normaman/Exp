"""Inference-only interventions on AdaIR's actual frequency interaction chain.

Clean-query/gate substitutions are GT-assisted counterfactuals, NOT restoration
methods or benchmark scores. Shift/mean controls may be out of distribution.
An empty *raw* low-frequency guide is not an inactive CA branch: zero queries
can still aggregate nonzero values. Never interpret this audit as causal proof.
This isolated entry does not edit models, training code, or checkpoints.
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]
OPERATIONS = (
    "guide_high_clean", "guide_low_clean",
    "guide_high_clean_rms", "guide_low_clean_rms",
    "guide_high_shift", "guide_low_shift",
    "gate_spatial_clean", "gate_channel_clean",
    "gate_spatial_mean", "gate_channel_mean",
)


def select_indices(samples, tasks, maximum, seed):
    """Fixed hash-random subset; align noise severities on the same clean scenes."""
    result = []
    for task in tasks:
        family = "denoise" if task < 3 else str(task)
        ids = [i for i, sample in enumerate(samples) if sample["de_type"] == task]
        ids.sort(key=lambda i: hashlib.sha256(
            f"{seed}:{family}:{samples[i]['clean_id']}".encode()).digest())
        result.extend(ids[:maximum] if maximum else ids)
    return result


def rms(value):
    return value.float().square().mean().sqrt()


def match_rms(source, reference):
    # One scalar per image, not per-channel/spatial normalization. Leave an
    # empty target guide empty; do not invent content for zero source energy.
    dims = tuple(range(1, source.ndim))
    a = source.float().square().mean(dims, keepdim=True).sqrt()
    b = reference.float().square().mean(dims, keepdim=True).sqrt()
    return (source.float() * b / a.clamp_min(1e-12)).to(reference.dtype)


def relative_error(value, reference):
    return float(rms(value.float() - reference.float()) / rms(reference).clamp_min(1e-12))


def _bands(module, image, feature):
    return module.fft(F.interpolate(image, feature.shape[-2:], mode="bilinear", align_corners=False))


@contextmanager
def intervention(model, clean, scale=None, operation=None, capture=False):
    """Temporary hooks; only one query source OR one gate output is replaced.

    In gate-clean modes, the clean query attends to the SAME native decoder
    feature. Its gate is transplanted, while native values/fusion inputs stay
    unchanged. This is not a clean-image end-to-end teacher forward.
    """
    if model.training:
        raise ValueError("Audit requires model.eval()")
    if operation is not None and (operation not in OPERATIONS or scale not in ("fre1", "fre2", "fre3")):
        raise ValueError("Unknown single-site intervention")
    handles, feature_rows = [], []
    try:
        if capture:
            for name in ("fre1", "fre2", "fre3"):
                module = getattr(model, name)

                def inspect(fre, inputs, name=name):
                    x, y = inputs[:2]
                    high, low = _bands(fre, x, y)
                    ch, cl = _bands(fre, clean, y)
                    ph, pl = fre.channel_cross_l(high, y), fre.channel_cross_h(low, y)
                    pch, pcl = fre.channel_cross_l(ch, y), fre.channel_cross_h(cl, y)
                    spatial = fre.frequency_refine.SpatialGate
                    channel = fre.frequency_refine.ChannelGate
                    feature_rows.append(dict(scale=name, height=y.shape[-2], width=y.shape[-1],
                        raw_high_rms=float(rms(high)), raw_low_rms=float(rms(low)),
                        raw_low_empty=bool(float(rms(low)) < 1e-12),
                        clean_raw_low_empty=bool(float(rms(cl)) < 1e-12),
                        raw_high_clean_rel_l2=relative_error(ch, high),
                        raw_low_clean_rel_l2=relative_error(cl, low),
                        post_ca_high_rms=float(rms(ph)), post_ca_low_rms=float(rms(pl)),
                        post_ca_high_clean_rel_l2=relative_error(pch, ph),
                        post_ca_low_clean_rel_l2=relative_error(pcl, pl),
                        spatial_gate_clean_rms_difference=float(rms(spatial(pch) - spatial(ph))),
                        channel_gate_clean_rms_difference=float(rms(channel(pcl) - channel(pl))),
                        residual_scale_rms=float(rms(fre.para1))))

                handles.append(module.register_forward_pre_hook(inspect))
        if operation is not None:
            module = getattr(model, scale)
            cache = {}
            if operation.startswith("guide_"):
                _, band, action = operation.split("_", 2)
                attention = module.channel_cross_l if band == "high" else module.channel_cross_h
                if action.startswith("clean"):
                    def prepare(fre, inputs):
                        cache["bands"] = _bands(fre, clean, inputs[1])
                    handles.append(module.register_forward_pre_hook(prepare))

                def replace_query(attention, inputs):
                    query, feature = inputs
                    if action == "shift":
                        changed = query.roll((max(1, query.shape[-2] // 2),
                                              max(1, query.shape[-1] // 2)), dims=(-2, -1))
                    else:
                        changed = cache["bands"][0 if band == "high" else 1]
                        if action == "clean_rms":
                            changed = match_rms(changed, query)
                    return changed.to(query.dtype), feature

                handles.append(attention.register_forward_pre_hook(replace_query))
            else:
                _, which, action = operation.split("_")
                gate = (module.frequency_refine.SpatialGate if which == "spatial"
                        else module.frequency_refine.ChannelGate)
                if action == "clean":
                    def prepare_gate(fre, inputs):
                        high, low = _bands(fre, clean, inputs[1])
                        processed = (fre.channel_cross_l(high, inputs[1]) if which == "spatial"
                                     else fre.channel_cross_h(low, inputs[1]))
                        # Direct forward deliberately bypasses our transplant hook.
                        cache["gate"] = gate.forward(processed)
                    handles.append(module.register_forward_pre_hook(prepare_gate))

                def replace_gate(gate, inputs, output):
                    if action == "clean":
                        return cache["gate"].to(output.dtype)
                    dims = (-2, -1) if which == "spatial" else (1,)
                    return output.mean(dims, keepdim=True).expand_as(output)

                handles.append(gate.register_forward_hook(replace_gate))
        yield feature_rows
    finally:
        for handle in reversed(handles):
            handle.remove()


def gradients(image):
    gray = (image.float() * image.new_tensor([.2989, .5870, .1140])[None, :, None, None]).sum(1, keepdim=True)
    kernel = image.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).float() / 8
    padded = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    return torch.cat((F.conv2d(padded, kernel[None, None]),
                      F.conv2d(padded, kernel.T[None, None])), 1)


def error_metrics(degraded, clean, restored, cell=16):
    """GT-defined texture strata and local error projections, not semantic labels.

    Projection onto x-y is a degradation-aligned error PROXY. Its orthogonal
    complement is NOT synonymous with texture loss. Texture gain <1 suggests
    attenuation, but by itself does not prove perceptually lost structure.
    """
    if clean.shape != degraded.shape or clean.shape != restored.shape or clean.shape[0] != 1:
        raise ValueError("Expected matching single RGB images")
    if any(size % cell for size in clean.shape[-2:]):
        raise ValueError("Cell size must divide image dimensions")
    x, y, out = degraded.float(), clean.float(), restored.float()
    error, degradation = out - y, x - y
    pool = lambda a: F.avg_pool2d(a, cell, cell)
    gy, go = gradients(y), gradients(out)
    energy = pool(gy.square().sum(1, keepdim=True))
    texture = (energy >= torch.quantile(energy, .75)) & (energy > 1e-8)
    flat = energy <= torch.quantile(energy, .25)
    pixel_mse = pool(error.square().mean(1, keepdim=True))
    ge = pool((go - gy).square().sum(1, keepdim=True))
    product = pool((go * gy).sum(1, keepdim=True))

    def mean_at(field, mask):
        return float(field[mask].mean()) if mask.any() else None

    # Local least-squares projection; alpha=1 for unprocessed input and 0
    # for perfect restoration (where degradation has nonzero energy).
    d2 = pool(degradation.square().mean(1, keepdim=True))
    dot = pool((error * degradation).mean(1, keepdim=True))
    valid = d2 > 1e-10
    alpha = dot / d2.clamp_min(1e-10)
    aligned = torch.where(valid, dot.square() / d2.clamp_min(1e-10), torch.zeros_like(dot))
    mse = float(error.square().mean())
    return dict(psnr=float(-10 * torch.log10(error.square().mean().clamp_min(1e-12))),
        mse=mse, texture_cell_fraction=float(texture.float().mean()),
        flat_cell_fraction=float(flat.float().mean()), texture_mse=mean_at(pixel_mse, texture),
        flat_mse=mean_at(pixel_mse, flat), texture_gradient_mse=mean_at(ge, texture),
        texture_gradient_gain=(float(product[texture].sum() / energy[texture].sum())
                               if texture.any() else None),
        degradation_aligned_coefficient=(float(dot[valid].sum() / d2[valid].sum())
                                         if valid.any() else None),
        positive_degradation_aligned_mse=float(torch.where(valid & (alpha > 0), aligned, 0.).mean()),
        orthogonal_error_mse=float((pixel_mse - aligned).clamp_min(0).mean()))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summary_rows(rows, bootstrap=500):
    groups = defaultdict(list)
    for row in rows:
        groups[row["carrier"], row["task"], row["intervention"]].append(row)
    result = []
    for (carrier, task, name), records in sorted(groups.items()):
        scenes = defaultdict(list)
        for row in records:
            scenes[row["scene"]].append(row["delta_psnr"])
        values = np.array([np.mean(v) for v in scenes.values()])
        low, high = None, None
        if len(values) >= 3 and bootstrap:
            rng = np.random.default_rng(381)
            estimates = values[rng.integers(0, len(values), (bootstrap, len(values)))].mean(1)
            low, high = (float(v) for v in np.quantile(estimates, [.025, .975]))
        item = dict(carrier=carrier, task=task, intervention=name, images=len(records),
                    independent_scenes=len(values), scene_mean_delta_psnr=float(values.mean()),
                    ci95_low=low, ci95_high=high,
                    image_win_fraction=float(np.mean([r["delta_psnr"] > 1e-6 for r in records])))
        for metric in ("psnr", "delta_texture_gradient_mse", "delta_flat_mse",
                       "delta_positive_degradation_aligned_mse", "output_change_rms"):
            good = [r[metric] for r in records if r.get(metric) is not None]
            item[metric] = float(np.mean(good)) if good else None
        result.append(item)
    return result


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    array = image.detach().float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    Image.fromarray(np.rint(array * 255).astype(np.uint8)).save(path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=ROOT / "ckpt/adair5d.ckpt")
    p.add_argument("--carriers", nargs="+", choices=("original", "frequency_fixed"),
                   default=["original", "frequency_fixed"])
    p.add_argument("--tasks", nargs="+", choices=("denoise_15", "denoise_25", "denoise_50", "derain", "dehaze"),
                   default=["denoise_15", "denoise_25", "denoise_50", "derain", "dehaze"])
    p.add_argument("--max-per-task", type=int, default=20, help="0 uses the full scene-held-out validation split")
    p.add_argument("--scales", nargs="+", choices=("fre1", "fre2", "fre3"), default=["fre1", "fre2", "fre3"])
    p.add_argument("--operations", nargs="+", choices=OPERATIONS, default=list(OPERATIONS))
    p.add_argument("--patch-size", type=int, default=192)
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--precision", choices=("32", "16-mixed"), default="32")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--save-images-per-task", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    return p


@torch.inference_mode()
def run(args):
    if args.patch_size < 32 or args.patch_size % 16 or args.max_per_task < 0:
        raise ValueError("Use a >=32 patch divisible by16 and nonnegative sample limit")
    if args.threads < 1 or args.bootstrap < 0 or args.save_images_per_task < 0:
        raise ValueError("Invalid CPU/bootstrap/image settings")
    for key in ("tasks", "carriers", "scales", "operations"):
        if len(set(getattr(args, key))) != len(getattr(args, key)):
            raise ValueError(f"Duplicate {key}")
    if args.device == "cpu" and args.precision != "32":
        raise ValueError("CPU audit requires FP32")
    if args.output.exists():
        raise FileExistsError("Choose a new output directory; existing results are never overwritten")
    if args.dry_run:
        print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))
        return
    from train_experiment import build_parser, load_model_weights, batch_ssim
    from utils.dataset_utils import AdaIRTrainDataset, TASK_NAMES, validation_group_key
    from net.model_frequency_expert_ablation import AdaIR
    if args.device == "cuda":
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data_args = build_parser().parse_args([])
    data_args.seed, data_args.validation_fraction = args.seed, .1
    data_args.patch_size, data_args.dataset_split = args.patch_size, "validation"
    data_args.de_type = args.tasks.copy()
    dataset = AdaIRTrainDataset(data_args)
    reverse = {name: key for key, name in TASK_NAMES.items()}
    selected = select_indices(dataset.sample_ids, [reverse[t] for t in args.tasks], args.max_per_task, args.seed)
    if not selected:
        raise ValueError("Empty validation subset")
    state = load_model_weights(args.ckpt)
    # Refuse partial/extra-key checkpoints. Native trained frequency_fixed
    # checkpoints may be audited alone, but never silently stripped to original.
    models = {}
    for carrier in args.carriers:
        model = AdaIR(configuration=carrier)
        expected = set(model.state_dict())
        missing, extra = expected - set(state), set(state) - expected
        if extra or any(not name.startswith(model.allowed_missing_from_original()) for name in missing):
            raise ValueError(f"Checkpoint incompatible with {carrier}: missing={sorted(missing)}, extra={sorted(extra)}")
        result = model.load_state_dict(state, strict=not missing)
        if set(result.missing_keys) != missing or result.unexpected_keys:
            raise RuntimeError("Unexpected initialization discrepancy")
        models[carrier] = model.eval().requires_grad_(False)
    source_paths = [Path(__file__), ROOT / "utils/dataset_utils.py", ROOT / "train_experiment.py",
                    *sorted((ROOT / "net").glob("*.py"))]
    settings = dict(version=1, checkpoint=str(args.ckpt.resolve()), checkpoint_sha256=file_digest(args.ckpt),
        no_training=True, diagnostic_gt_interventions=True, official_test_score=False,
        split="scene-held-out training validation; already used for model selection, not independent test",
        carriers=args.carriers, tasks=args.tasks, scales=args.scales, operations=args.operations,
        seed=args.seed, patch_size=args.patch_size, device=args.device, precision=args.precision,
        crop="deterministic center crops; hash-random fixed subset; aligned noise scenes",
        num_samples_per_carrier=len(selected), bootstrap=args.bootstrap,
        sources_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in source_paths]),
        limitations=["clean guides/gates leak GT: diagnostic only", "shift/mean controls may be OOD",
            "error projections are proxies, not semantic structure/degradation separation",
            "exploratory multiple comparisons; no corrected significance claims",
            "original vs frequency_fixed changes band definition, not only the interaction operator"],
        samples=[dict(index=i, **dataset.sample_ids[i]) for i in selected])
    args.output.mkdir(parents=True)
    atomic_json(args.output / "settings.json", settings)
    device = torch.device(args.device)
    rows, feature_rows, finished = [], [], []
    started = time.monotonic()
    for carrier, model in models.items():
        model.to(device)
        task_counts = defaultdict(int)
        for position, index in enumerate(selected):
            sample = dataset.sample_ids[index]
            _, x, y = dataset[index]
            x, y = x[None].to(device), y[None].to(device)
            task = TASK_NAMES[sample["de_type"]]
            scene = ("denoise" if sample["de_type"] < 3 else task) + ":" + validation_group_key(sample)
            prefix = dict(carrier=carrier, sample=index, task=task, scene=scene)
            amp = lambda: (torch.autocast("cuda", dtype=torch.float16)
                           if args.precision == "16-mixed" else nullcontext())
            with amp(), intervention(model, y, capture=True) as features:
                native = model(x).float()
            if not torch.isfinite(native).all():
                raise RuntimeError("Nonfinite native prediction")
            feature_rows.extend(dict(**prefix, **f) for f in features)
            base = error_metrics(x, y, native)
            base["ssim"] = float(batch_ssim(native.clamp(0, 1), y)[0])
            # Match the training validation: PSNR is clamped; decomposition and
            # gradient diagnostics remain raw to expose overshoot/undershoot.
            base["psnr"] = float(-10 * (native.clamp(0, 1) - y).square().mean().clamp_min(1e-12).log10())
            save = task_counts[task] < args.save_images_per_task
            folder = args.output / "images" / carrier / task / str(index)
            if save:
                save_image(folder / "input.png", x)
                save_image(folder / "clean_DIAGNOSTIC_ONLY.png", y)
                save_image(folder / "native.png", native)
            conditions = [(None, None)] + [(s, op) for s in args.scales for op in args.operations]
            for scale, operation in conditions:
                name = "native" if operation is None else f"{scale}__{operation}"
                if operation is None:
                    output, metrics = native, base.copy()
                else:
                    with amp(), intervention(model, y, scale, operation):
                        output = model(x).float()
                    if not torch.isfinite(output).all():
                        raise RuntimeError(f"Nonfinite intervention: {name}")
                    metrics = error_metrics(x, y, output)
                    metrics["psnr"] = float(-10 * (output.clamp(0, 1) - y).square().mean().clamp_min(1e-12).log10())
                    metrics["ssim"] = float(batch_ssim(output.clamp(0, 1), y)[0])
                    if save:
                        save_image(folder / f"{name}__DIAGNOSTIC_ONLY.png", output)
                row = dict(**prefix, intervention=name, **metrics,
                           delta_psnr=metrics["psnr"] - base["psnr"],
                           delta_ssim=metrics["ssim"] - base["ssim"],
                           output_change_rms=float(rms(output - native)))
                for metric in ("texture_gradient_mse", "flat_mse", "positive_degradation_aligned_mse"):
                    row[f"delta_{metric}"] = (metrics[metric] - base[metric]
                                               if metrics[metric] is not None and base[metric] is not None else None)
                rows.append(row)
            task_counts[task] += 1
            write_csv(args.output / "per_image.csv", rows)
            write_csv(args.output / "features.csv", feature_rows)
            boundary = position + 1 == len(selected) or dataset.sample_ids[selected[position+1]]["de_type"] != sample["de_type"]
            write_csv(args.output / "summary.csv", summary_rows(rows, args.bootstrap if boundary else 0))
            if boundary:
                finished.append(dict(carrier=carrier, task=task, images=task_counts[task]))
            atomic_json(args.output / "progress.json", dict(completed_tasks=finished,
                carrier=carrier, processed_in_carrier=position+1, total_in_carrier=len(selected),
                elapsed_seconds=time.monotonic()-started))
            print(f"{carrier} {position+1}/{len(selected)} {task} native={base['psnr']:.4f}dB "
                  f"elapsed={time.monotonic()-started:.1f}s", flush=True)
        model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_csv(args.output / "summary.csv", summary_rows(rows, args.bootstrap))
    atomic_json(args.output / "complete.json", dict(status="complete", no_training=True,
        diagnostic_only=True, samples=len(selected)*len(models), predictions=len(rows),
        elapsed_seconds=time.monotonic()-started))
    print(f"Diagnostic results: {args.output}", flush=True)


if __name__ == "__main__":
    run(parser().parse_args())
