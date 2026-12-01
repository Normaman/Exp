"""Read-only V2 interventions and task-gradient screening at a pinned checkpoint.

No optimizer, optimizer step, parameter mutation, or formal training launch.
Spatial shuffles are OOD sensitivity controls, not trained ablations. Gradient
repetition at ONE checkpoint is not evidence of conflict across training epochs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import gc
import itertools
import json
import math
from pathlib import Path
import random
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

from .operators import LocalCrossBandRefine
from experiments.frequency_interaction_audit import (
    error_metrics, gradients, save_image, select_indices, write_csv,
)
from utils.evaluation_progress import atomic_json, file_digest

LEVELS = ("fre1", "fre2", "fre3")
TASKS = ("denoise_25", "derain", "dehaze", "deblur", "enhance")
MODES = ("native", "no_wavelet", "zero_messages", "shuffle_prompt", "shuffle_condition")
ROIS = {"24": (190, 25, 310, 170), "74": (5, 193, 225, 242)}


def shifted(x):
    return x.roll((max(1, x.shape[-2] // 2), max(1, x.shape[-1] // 2)), (-2, -1))


@contextmanager
def intervention(model, mode="native", levels=LEVELS):
    """Temporary in-memory interventions; restore every hook/method on exit.

    no_wavelet returns restoration S, NOT zero and NOT a bypass of the whole Fre.
    zero_messages zeroes only the middle message input of band_update; target
    state and guidance remain. shuffle_condition shifts both P and G, not V.
    """
    if model.training or mode not in MODES or not set(levels).issubset(LEVELS):
        raise ValueError("Expected eval model and valid mode/scales")
    hooks, restorations = [], []
    stats = {}
    try:
        for level in LEVELS:
            module = getattr(model, level).frequency_refine
            if not isinstance(module, LocalCrossBandRefine):
                raise TypeError("This diagnostic is ONLY for the actual V2 replacement")
            selected = level in levels
            old_stats = module.latest_stats
            restorations.append(lambda m=module, s=old_stats: setattr(m, "latest_stats", s))

            def capture_gate(m, inputs, output, level=level):
                g = torch.sigmoid(output.detach().float())
                stats.setdefault(level, {}).update(
                    gate_mean=float(g.mean()), gate_std=float(g.std(unbiased=False)),
                    gate_spatial_std=float(g.std((-2, -1), unbiased=False).mean()),
                    gate_min=float(g.min()), gate_max=float(g.max()))
            hooks.append(module.compatibility.register_forward_hook(capture_gate))

            if selected and mode == "zero_messages":
                def remove_message(m, inputs):
                    target, message, guide = inputs[0].chunk(3, dim=1)
                    return (torch.cat((target, torch.zeros_like(message), guide), dim=1),)
                hooks.append(module.band_update.register_forward_pre_hook(remove_message))

            def capture_message(m, inputs, level=level):
                target, message, guide = inputs[0].detach().float().chunk(3, dim=1)
                stats.setdefault(level, {}).update(
                    message_rms=float(message.square().mean().sqrt()),
                    target_rms=float(target.square().mean().sqrt()),
                    guide_rms=float(guide.square().mean().sqrt()))
            hooks.append(module.band_update.register_forward_pre_hook(capture_message))

            for attr in ("forward_with_context", "_get_prompt_bands"):
                existed = attr in module.__dict__
                previous = module.__dict__.get(attr)
                def restore(m=module, a=attr, e=existed, p=previous):
                    if e:
                        setattr(m, a, p)
                    else:
                        m.__dict__.pop(a, None)
                restorations.append(restore)

            original = module.forward_with_context
            def call(m, low, high, *, image, restoration, original=original,
                     selected=selected, level=level):
                out = (restoration if selected and mode == "no_wavelet" else
                       original(low, high, image=image, restoration=restoration))
                correction = (out - restoration).detach().float()
                stats.setdefault(level, {}).update(
                    correction_rms=float(correction.square().mean().sqrt()),
                    state_rms=float(restoration.detach().float().square().mean().sqrt()))
                return out
            module.forward_with_context = types.MethodType(call, module)
            if selected and mode in ("shuffle_prompt", "shuffle_condition"):
                old_prompt = module._get_prompt_bands
                def prompt(m, image, size, old_prompt=old_prompt):
                    return tuple(shifted(b) for b in old_prompt(image, size))
                module._get_prompt_bands = types.MethodType(prompt, module)
            if selected and mode == "shuffle_condition":
                hooks.append(module.guide_encoder.register_forward_hook(
                    lambda m, inputs, output: shifted(output)))
        yield stats
    finally:
        for hook in reversed(hooks):
            hook.remove()
        for restore in reversed(restorations):
            restore()


def image_metrics(x, y, output, native, roi=None):
    """Fixed GT masks; all comparisons use the exact same image arrays.

    kept structure = strong GT gradients where INPUT gradient error is in the
    lower half of those positions. It is an operational mask, not a semantic
    guarantee that a pixel is rain-free. Flat residual is likewise only a proxy.
    """
    output = output.float()
    if not torch.isfinite(output).all():
        raise RuntimeError("Nonfinite diagnostic output")
    clipped = output.clamp(0, 1)
    result = error_metrics(x, y, clipped)
    result["output_change_rms"] = float((output - native).square().mean().sqrt())
    result["clipped_output_change_rms"] = float(
        (clipped - native.clamp(0, 1)).square().mean().sqrt())
    gy, gx, go = gradients(y), gradients(x), gradients(clipped)
    energy = gy.square().sum(1, keepdim=True)
    support = (energy >= torch.quantile(energy, .75)) & (energy > 1e-8)
    input_error = (gx - gy).square().sum(1, keepdim=True)
    keep = support & (input_error <= torch.quantile(input_error[support], .5)) if support.any() else support
    restored_error = (go - gy).square().sum(1, keepdim=True)
    result["keep_pixel_count"] = int(keep.sum())
    for key, field in (("keep_gradient_mse", restored_error),
                       ("input_keep_gradient_mse", input_error)):
        result[key] = float(field[keep].mean()) if keep.any() else None
    result["keep_harmed_fraction"] = float(
        (restored_error[keep] > input_error[keep]).float().mean()) if keep.any() else None
    if roi is not None:
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= y.shape[-1] and 0 <= y0 < y1 <= y.shape[-2]):
            raise ValueError("Historical ROI is outside the original image")
        err = (clipped - y)[..., y0:y1, x0:x1].square().mean()
        result["roi_psnr"] = float(-10 * err.clamp_min(1e-12).log10())
        result["roi_gradient_mse"] = float(restored_error[..., y0:y1, x0:x1].mean())
    return result


def parameter_group(name):
    if name.startswith(("patch_embed.", "encoder_level", "down1_2.", "down2_3.", "down3_4.")):
        return "encoder"
    if name.startswith("latent."):
        return "latent"
    if name.startswith(("up", "reduce_chan", "decoder_level", "refinement.", "output.")):
        return "decoder"
    if name.startswith(("fre1.", "fre2.", "fre3.")):
        return "frequency"
    return "other"


def cosine(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return float(torch.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else None


def describe(values, seed=613):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(values):
        return dict(count=0, mean=None, median=None, mean_ci95=None)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(2000, len(values)))].mean(1)
    return dict(count=len(values), mean=float(values.mean()), median=float(np.median(values)),
                minimum=float(values.min()), maximum=float(values.max()),
                mean_ci95=[float(v) for v in np.quantile(means, [.025, .975])])


def summarize_interventions(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["cohort"], row["task"], row["mode"], row["scale"])].append(row)
    keys = ("delta_psnr", "output_change_rms", "clipped_output_change_rms",
            "delta_texture_gradient_mse", "delta_keep_gradient_mse", "delta_flat_mse",
            "delta_roi_gradient_mse", "delta_roi_psnr")
    return [dict(cohort=c, task=t, mode=m, scale=s, images=len(records),
                 metrics={k: describe([r.get(k) for r in records]) for k in keys})
            for (c, t, m, s), records in grouped.items()]


def summarize_gradients(norms, pairs, consistency):
    result = dict(norms=[], pairs=[], within_task_consistency=[])
    for destination, records, grouping, field in (
        ("norms", norms, ("group", "task"), "l2"),
        ("pairs", pairs, ("group", "task_a", "task_b"), "cosine"),
        ("within_task_consistency", consistency, ("group", "task"), "cosine"),
    ):
        buckets = defaultdict(list)
        for row in records:
            buckets[tuple(row[k] for k in grouping)].append(row[field])
        for key, vals in buckets.items():
            item = dict(zip(grouping, key), **describe(vals))
            valid = [v for v in vals if v is not None]
            if field == "cosine":
                item["negative_fraction"] = sum(v < 0 for v in valid) / len(valid) if valid else None
                item["below_minus_0_05_fraction"] = sum(v < -.05 for v in valid) / len(valid) if valid else None
            result[destination].append(item)
    return result


def make_dataset(recipe, split):
    from train_experiment import build_parser
    from utils.dataset_utils import AdaIRTrainDataset
    opts = build_parser().parse_args([])
    opts.seed, opts.patch_size = recipe["seed"], recipe["patch_size"]
    opts.validation_fraction, opts.dataset_split = recipe["validation_fraction"], split
    opts.de_type = list(recipe["tasks"])
    opts.data_file_dir = recipe["lists_root"].rstrip("/") + "/"
    for field, folder in (("denoise", "Denoise"), ("derain", "Derain"),
                          ("dehaze", "Dehaze"), ("gopro", "Deblur"), ("enhance", "Enhance")):
        setattr(opts, field + "_dir", str(Path(recipe["train_root"]) / folder) + "/")
    return AdaIRTrainDataset(opts)


def examples(root):
    from evaluate_experiment import load_rgb, to_tensor
    for image, roi in ROIS.items():
        paths = [root / "derain/Rain100L" / folder / (image + ".png") for folder in ("input", "target")]
        if not all(p.is_file() for p in paths):
            raise FileNotFoundError(f"Historical image required, not silently skipped: {paths}")
        x, y = [to_tensor(load_rgb(p), torch.device("cpu")) for p in paths]
        yield dict(cohort="historical_test_illustration", task="derain", image=image,
                   source_paths=[str(p) for p in paths], source_sha256=[file_digest(p) for p in paths],
                   roi=list(roi)), x, y


@torch.inference_mode()
def contribution(model, dataset, args):
    from utils.dataset_utils import TASK_NAMES, validation_group_key
    indices = select_indices(dataset.sample_ids, [1, 3], args.per_task, args.seed)
    samples = []
    for index in indices:
        _, x, y = dataset[index]
        sample = dataset.sample_ids[index]
        samples.append((dict(cohort="validation_crop", task=TASK_NAMES[sample["de_type"]],
            image=str(sample["clean_id"]), dataset_index=index, scene=validation_group_key(sample)),
            x[None], y[None]))
    samples.extend(examples(args.test_root))
    rows, features, sample_records = [], [], []
    started = time.monotonic()
    for i, (meta, x, y) in enumerate(samples):
        x, y = x.to(args.device), y.to(args.device)
        plans = [(m, LEVELS) for m in MODES]
        if meta["cohort"] == "historical_test_illustration" or (
                sum(r["task"] == meta["task"] for r in sample_records) < args.scale_per_task):
            plans += [(m, (level,)) for level in LEVELS for m in ("no_wavelet", "zero_messages")]
        native, baseline = None, None
        for mode, levels in plans:
            with intervention(model, mode, levels) as stats:
                output = model(x).float()
            if native is None:
                native = output
                baseline = image_metrics(x, y, output, native, meta.get("roi"))
            metrics = image_metrics(x, y, output, native, meta.get("roi"))
            row = dict(**meta, mode=mode, scale="all" if levels == LEVELS else levels[0], **metrics)
            for key in ("psnr", "texture_gradient_mse", "keep_gradient_mse", "flat_mse",
                        "roi_gradient_mse", "roi_psnr"):
                row["delta_" + key] = (metrics[key] - baseline[key]
                    if metrics.get(key) is not None and baseline.get(key) is not None else None)
            rows.append(row)
            features.extend(dict(**meta, mode=mode, scale=row["scale"], module=level, **s)
                            for level, s in stats.items())
            if meta["cohort"] == "historical_test_illustration":
                path = args.output / "images" / meta["image"]
                if mode == "native":
                    save_image(path / "input.png", x)
                    save_image(path / "target_GT_for_metrics_only.png", y)
                filename = f"{mode}-{row['scale']}"
                save_image(path / (filename + ".png"), output)
                x0, y0, x1, y1 = meta["roi"]
                save_image(path / (filename + "-roi.png"), output[..., y0:y1, x0:x1])
        sample_records.append(meta)
        write_csv(args.output / "interventions.csv", rows)
        write_csv(args.output / "module_stats.csv", features)
        atomic_json(args.output / "contribution-summary.json", summarize_interventions(rows))
        atomic_json(args.output / "contribution-progress.json", dict(processed=i+1, total=len(samples),
                    elapsed_seconds=time.monotonic()-started, samples=sample_records))
        print(f"CONTRIBUTION {i+1}/{len(samples)} {meta['task']} {meta['image']} "
              f"{time.monotonic()-started:.1f}s", flush=True)
    return dict(samples=len(samples), forward_passes=len(rows), status="complete")


def task_gradients(model, dataset, args):
    from utils.dataset_utils import TASK_NAMES, validation_group_key
    pairs = [(name, p) for name, p in model.named_parameters()
             if not model.is_permanently_frozen_parameter(name)]
    for _, p in pairs:
        p.requires_grad_(True)
    by_group = defaultdict(list)
    for i, (name, _) in enumerate(pairs):
        by_group[parameter_group(name)].append(i)
    pools = {}
    rng = random.Random(args.seed)
    for task in TASKS:
        # One representative per scene: repeated haze variants/GoPro frames
        # are NOT treated as independent scenes in this screening.
        scene_ids = defaultdict(list)
        for i, s in enumerate(dataset.sample_ids):
            if TASK_NAMES[s["de_type"]] == task:
                scene_ids[validation_group_key(s)].append(i)
        scene_keys = sorted(scene_ids)
        rng.shuffle(scene_keys)
        needed = args.rounds * args.gradient_batch
        if len(scene_keys) < needed:
            raise ValueError(f"Not enough independent training scenes for {task}: {len(scene_keys)} < {needed}")
        pools[task] = [rng.choice(scene_ids[k]) for k in scene_keys[:needed]]
    norms, pair_rows, consistency, sample_records, losses = [], [], [], [], []
    means, previous = {}, {}
    start = time.monotonic()
    for round_id in range(args.rounds):
        vectors = {}
        for task_i, task in enumerate(TASKS):
            vectors[task] = {g: torch.zeros(sum(pairs[i][1].numel() for i in ids))
                             for g, ids in by_group.items()}
            for j in range(args.gradient_batch):
                seed = args.seed + round_id * 1000 + task_i * 10 + j
                random.seed(seed); np.random.seed(seed % 2**32); torch.manual_seed(seed)
                index = pools[task][round_id * args.gradient_batch + j]
                _, x, y = dataset[index]
                sample_records.append(dict(round=round_id+1, task=task, index=index, seed=seed,
                    scene=validation_group_key(dataset.sample_ids[index]), sample=dataset.sample_ids[index]))
                x, y = x[None].to(args.device), y[None].to(args.device)
                output = model(x)
                loss = F.l1_loss(output.float(), y.float())
                gs = torch.autograd.grad(loss, [p for _, p in pairs], allow_unused=True)
                losses.append(dict(round=round_id+1, task=task, sample=j, l1=float(loss.detach())))
                for group, ids in by_group.items():
                    flat = torch.cat([(gs[i].detach().float().cpu().reshape(-1) if gs[i] is not None
                                       else torch.zeros(pairs[i][1].numel())) for i in ids])
                    if not torch.isfinite(flat).all():
                        raise RuntimeError(f"Nonfinite gradient {round_id} {task} {group}")
                    vectors[task][group].add_(flat, alpha=1/args.gradient_batch)
                del gs, loss, output, flat
            for group, vector in vectors[task].items():
                n = float(vector.norm())
                norms.append(dict(round=round_id+1, task=task, group=group, l2=n,
                                  rms=n/math.sqrt(vector.numel()), parameters=vector.numel()))
                key = (task, group)
                means.setdefault(key, torch.zeros_like(vector)).add_(vector, alpha=1/args.rounds)
                if key in previous:
                    consistency.append(dict(round=round_id+1, task=task, group=group,
                                            cosine=cosine(previous[key], vector)))
            print(f"GRADIENT round {round_id+1}/{args.rounds} {task} "
                  f"elapsed {time.monotonic()-start:.1f}s", flush=True)
        for group in by_group:
            for a, b in itertools.combinations(TASKS, 2):
                pair_rows.append(dict(round=round_id+1, group=group, task_a=a, task_b=b,
                                      cosine=cosine(vectors[a][group], vectors[b][group])))
        previous = {(t, g): v for t, groups in vectors.items() for g, v in groups.items()}
        write_csv(args.output / "gradient-norms.csv", norms)
        write_csv(args.output / "gradient-pairs.csv", pair_rows)
        write_csv(args.output / "gradient-within-task.csv", consistency)
        write_csv(args.output / "gradient-losses.csv", losses)
        summary = summarize_gradients(norms, pair_rows, consistency)
        summary["mean_gradient_pair_cosines"] = [dict(group=g, task_a=a, task_b=b,
            cosine=cosine(means[(a, g)], means[(b, g)]))
            for g in by_group for a, b in itertools.combinations(TASKS, 2)]
        atomic_json(args.output / "gradient-summary.json", summary)
        atomic_json(args.output / "gradient-progress.json", dict(completed_rounds=round_id+1,
                    total_rounds=args.rounds, samples=sample_records,
                    elapsed_seconds=time.monotonic()-start))
        del vectors
        gc.collect()
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Read-only autograd diagnostic unexpectedly populated .grad")
    return dict(rounds=args.rounds, per_task_batch=args.gradient_batch,
                independent_train_scenes_per_task=args.rounds*args.gradient_batch, status="complete")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--test-root", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--stage", choices=("both", "contribution", "gradients"), default="both")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--test-root", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--stage", choices=("both", "contribution", "gradients"), default="both")
    p.add_argument("--per-task", type=int, default=12)
    p.add_argument("--scale-per-task", type=int, default=2)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--gradient-batch", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=6132026)
    return p


def main():
    args = parser().parse_args()
    if min(args.per_task, args.rounds, args.gradient_batch, args.threads) < 1 or args.scale_per_task < 0:
        raise ValueError("Invalid bounded sample budget")
    if args.device == "cuda":
        from .run import check_gpu_idle
        check_gpu_idle()
    if args.output.exists():
        raise FileExistsError("Use a new diagnostic output; formal runs are never overwritten")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    digest = file_digest(args.ckpt)
    cfg = json.loads(args.config.read_text())
    recipe = cfg["source_recipe"]
    saved = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    variant = saved["hyper_parameters"]["model_variant"]
    if variant != "cart_ablation_fre_replace_v2_proposal":
        raise RuntimeError("Expected actual proposal checkpoint")
    from utils.model_factory import build_model
    model = build_model(variant, decoder=True)
    model.load_state_dict({k.removeprefix("net."):v for k,v in saved["state_dict"].items()}, strict=True)
    epoch, step = int(saved["epoch"])+1, int(saved["global_step"])
    del saved; gc.collect()
    model.eval().requires_grad_(False).to(args.device)
    initial_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
    args.output.mkdir(parents=True)
    manifest = dict(checkpoint=str(args.ckpt.resolve()), checkpoint_sha256=digest,
        completed_human_epoch=epoch, global_step=step, no_training=True, optimizer_steps=0,
        precision="FP32_no_TF32", device=args.device, config=str(args.config.resolve()),
        config_sha256=file_digest(args.config), diagnostic_source_sha256=file_digest(__file__),
        operator_sha256=file_digest(Path(__file__).with_name("operators.py")),
        sample_seed=args.seed, split_seed=recipe["seed"], patch_size=recipe["patch_size"],
        recipe=recipe, bounded_budgets=dict(per_task=args.per_task, scale_per_task=args.scale_per_task,
                                           rounds=args.rounds, gradient_batch=args.gradient_batch),
        limitations=["Validation crops are exploratory checkpoint-selection samples, not standard test scores",
          "Image24/74 are fixed historical test illustrations, not samples for checkpoint selection",
          "GT used for metrics only; structural/flat masks are proxies, not semantic labels",
          "Interventions can be out of distribution; sensitivity is not causal architecture proof",
          "Repeated task gradients at one checkpoint do NOT establish persistence across training epochs",
          "Raw L1 gradient cosines do not predict the complete momentum/preconditioned Adam update",
          "Bootstrap intervals are exploratory, not multiplicity corrected"])
    atomic_json(args.output / "manifest.json", manifest)
    results = {}
    if args.stage in ("both", "contribution"):
        results["contribution"] = contribution(model, make_dataset(recipe, "validation"), args)
    if args.stage in ("both", "gradients"):
        results["gradients"] = task_gradients(model, make_dataset(recipe, "train"), args)
    for k,v in model.state_dict().items():
        if not torch.equal(initial_state[k], v.detach().cpu()):
            raise RuntimeError(f"Diagnostic changed model state: {k}")
    if file_digest(args.ckpt) != digest:
        raise RuntimeError("Pinned source checkpoint changed")
    atomic_json(args.output / "complete.json", dict(status="complete", model_state_unchanged=True,
        checkpoint_unchanged=True, optimizer_steps=0, **results))
    print("COMPLETE " + str(args.output), flush=True)


if __name__ == "__main__":
    main()
