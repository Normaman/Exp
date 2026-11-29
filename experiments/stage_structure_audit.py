"""Frozen-weight stage screening on original AdaIR, not a training experiment.

Same-resolution provisional readouts reuse the FINAL image head: earlier heads
are uncalibrated, so worsening readouts alone do not prove structure loss.
Residual/skip attenuation is an intervention, not a fair trained architecture
comparison. Clean encoder skips leak GT and are NOT deployable upper bounds.
All statistics are exploratory on the checkpoint-selection validation split.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiments.frequency_interaction_audit import (
    error_metrics, match_rms, rms, save_image, select_indices, summary_rows, write_csv,
)
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("latent", "decoder_level3", "decoder_level2", "decoder_level1", "refinement")
SKIP_TARGETS = {"skip3": "reduce_chan_level3", "skip2": "reduce_chan_level2",
                "skip1": "decoder_level1"}


def conditions(model, gains=(0., .5)):
    result = []
    for stage in STAGES:
        result.append(dict(name=f"{stage}__stage_gain0", kind="stage", target=stage, gain=0.))
        for part in ("attn", "ffn"):
            result.append(dict(name=f"{stage}__all_{part}_gain0.5", kind="group",
                               target=stage, part=part, gain=.5))
    for stage in ("decoder_level1", "refinement"):
        for i in range(len(getattr(model, stage))):
            for part in ("attn", "ffn"):
                for gain in gains:
                    target = f"{stage}.{i}.{part}"
                    result.append(dict(name=f"{target}__gain{gain:g}", kind="part", target=target, gain=gain))
    for skip in SKIP_TARGETS:
        for gain in gains:
            result.append(dict(name=f"{skip}__gain{gain:g}", kind="skip", target=skip, gain=gain))
        for equal_energy in (False, True):
            result.append(dict(name=f"{skip}__clean" + ("_rms" if equal_energy else ""),
                               kind="clean_skip", target=skip, equal_energy=equal_energy))
    return result


@contextmanager
def intervene(model, condition, clean=None):
    if model.training:
        raise ValueError("Frozen stage audit requires eval()")
    handles = []
    kind, target = condition["kind"], condition["target"]
    try:
        if kind in ("part", "group"):
            modules = ([model.get_submodule(target)] if kind == "part" else
                       [getattr(block, condition["part"]) for block in getattr(model, target)])

            def scale(module, inputs, output):
                return output * condition["gain"] if condition["gain"] else torch.zeros_like(output)

            handles.extend(module.register_forward_hook(scale) for module in modules)
        elif kind == "stage":
            def replace_stage(module, inputs, output):
                if output.shape != inputs[0].shape:
                    raise ValueError("Cannot bypass a shape-changing stage")
                return inputs[0] if not condition["gain"] else inputs[0] + condition["gain"] * (output - inputs[0])
            handles.append(model.get_submodule(target).register_forward_hook(replace_stage))
        elif kind in ("skip", "clean_skip"):
            def replace_skip(module, inputs):
                joined = inputs[0]
                if joined.shape[1] % 2:
                    raise ValueError("Expected two equally sized concatenated branches")
                decoder, native_skip = joined.chunk(2, dim=1)
                if kind == "skip":
                    changed = native_skip * condition["gain"]
                else:
                    if clean is None or target not in clean or clean[target].shape != native_skip.shape:
                        raise ValueError("Missing aligned clean encoder skip")
                    changed = clean[target]
                    if condition["equal_energy"]:
                        changed = match_rms(changed, native_skip)
                return (torch.cat((decoder, changed.to(native_skip.dtype)), dim=1), *inputs[1:])
            handles.append(model.get_submodule(SKIP_TARGETS[target]).register_forward_pre_hook(replace_skip))
        else:
            raise ValueError(f"Unknown intervention {kind}")
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()


@torch.inference_mode()
def clean_encoder_skips(model, clean):
    a = model.encoder_level1(model.patch_embed(clean))
    b = model.encoder_level2(model.down1_2(a))
    c = model.encoder_level3(model.down2_3(b))
    return dict(skip1=a, skip2=b, skip3=c)


@torch.inference_mode()
def readouts(model, image):
    """Same C/H/W readouts only. No arbitrary latent-channel image proxies."""
    handles, outputs = [], {}

    def store(name, feature):
        outputs[name] = model.output(feature).float() + image.float()

    handles.append(model.decoder_level1.register_forward_pre_hook(
        lambda module, inputs: store("decoder_level1_input", inputs[0])))
    for stage in ("decoder_level1", "refinement"):
        for i, block in enumerate(getattr(model, stage)):
            def capture(module, inputs, output, name=f"{stage}.{i}"):
                store(name, output)
            handles.append(block.register_forward_hook(capture))
    try:
        native = model(image).float()
    finally:
        for handle in handles:
            handle.remove()
    return native, outputs


def metrics(image, clean, prediction):
    from train_experiment import batch_ssim
    result = error_metrics(image, clean, prediction)
    clipped = prediction.float().clamp(0, 1)
    result["psnr"] = float(-10 * (clipped - clean.float()).square().mean().clamp_min(1e-12).log10())
    result["ssim"] = float(batch_ssim(clipped, clean.float())[0])
    return result


def record(prefix, name, image, clean, output, native, baseline):
    values = metrics(image, clean, output)
    if not all(torch.isfinite(v).all() for v in (output,)):
        raise RuntimeError(f"Nonfinite prediction {name}")
    row = dict(**prefix, intervention=name, **values,
               delta_psnr=values["psnr"] - baseline["psnr"],
               delta_ssim=values["ssim"] - baseline["ssim"],
               output_change_rms=float(rms(output - native)))
    for key in ("texture_gradient_mse", "flat_mse", "positive_degradation_aligned_mse"):
        row[f"delta_{key}"] = (values[key] - baseline[key]
                               if values[key] is not None and baseline[key] is not None else None)
    return row


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=ROOT / "ckpt/adair5d.ckpt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--tasks", nargs="+", choices=("denoise_15", "denoise_25", "denoise_50", "derain", "dehaze"),
                   default=["denoise_50", "derain", "dehaze"])
    p.add_argument("--max-per-task", type=int, default=20)
    p.add_argument("--patch-size", type=int, default=192)
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--save-images-per-task", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    return p


@torch.inference_mode()
def run(args):
    if args.patch_size < 32 or args.patch_size % 16 or args.max_per_task < 0:
        raise ValueError("Invalid patch/sample settings")
    if args.threads < 1 or args.bootstrap < 0 or args.save_images_per_task < 0 or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Invalid task/CPU/report settings")
    if args.output.exists():
        raise FileExistsError("Choose a fresh audit directory")
    if args.dry_run:
        print(vars(args))
        return
    from train_experiment import build_parser, load_model_weights
    from net.model_frequency_expert_ablation import AdaIR
    from utils.dataset_utils import AdaIRTrainDataset, TASK_NAMES, validation_group_key
    if args.device == "cuda":
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AdaIR(configuration="original").eval().requires_grad_(False)
    model.load_state_dict(load_model_weights(args.ckpt), strict=True)
    model.to(args.device)
    opts = build_parser().parse_args([])
    opts.seed, opts.validation_fraction, opts.patch_size = args.seed, .1, args.patch_size
    opts.dataset_split, opts.de_type = "validation", args.tasks.copy()
    data = AdaIRTrainDataset(opts)
    reverse = {name: key for key, name in TASK_NAMES.items()}
    indices = select_indices(data.sample_ids, [reverse[t] for t in args.tasks], args.max_per_task, args.seed)
    if not indices:
        raise ValueError("Empty validation selection")
    modes = conditions(model)
    paths = [Path(__file__), ROOT / "experiments/frequency_interaction_audit.py",
             ROOT / "train_experiment.py", ROOT / "utils/dataset_utils.py", *sorted((ROOT / "net").glob("*.py"))]
    settings = dict(checkpoint=str(args.ckpt.resolve()), checkpoint_sha256=file_digest(args.ckpt),
        no_training=True, carrier="original_integer_masks_FP32_FFT", precision="FP32_no_TF32",
        tasks=args.tasks, seed=args.seed, patch_size=args.patch_size, device=args.device,
        bootstrap=args.bootstrap, samples=[dict(index=i, **data.sample_ids[i]) for i in indices],
        conditions=modes, source_sha256=protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in paths]),
        split="checkpoint-selection scene holdout; exploratory, not independent test",
        limitations=["final-head early readouts are uncalibrated and do not alone establish loss",
            "attenuation/bypass measures reliance or local harm, not the potential of a trained replacement",
            "clean skip substitutions use GT; not deployable or theoretical upper bounds",
            "many exploratory comparisons; CIs not multiplicity corrected",
            "192px crops do not establish full-image or other-resolution behavior"])
    args.output.mkdir(parents=True)
    atomic_json(args.output / "settings.json", settings)
    rows, readout_rows, counts = [], [], {}
    started = time.monotonic()
    for position, index in enumerate(indices):
        sample = data.sample_ids[index]
        _, x, y = data[index]
        x, y = x[None].to(args.device), y[None].to(args.device)
        task = TASK_NAMES[sample["de_type"]]
        scene = ("denoise" if sample["de_type"] < 3 else task) + ":" + validation_group_key(sample)
        prefix = dict(carrier="original", sample=index, task=task, scene=scene)
        native, provisional = readouts(model, x)
        baseline = metrics(x, y, native)
        oracle = clean_encoder_skips(model, y)
        save = counts.get(task, 0) < args.save_images_per_task
        folder = args.output / "images" / task / str(index)
        if save:
            save_image(folder / "input.png", x)
            save_image(folder / "clean_DIAGNOSTIC_ONLY.png", y)
            save_image(folder / "native.png", native)
        for name, output in provisional.items():
            readout_rows.append(record(prefix, name, x, y, output, native, baseline))
            if save:
                save_image(folder / f"READOUT_UNCALIBRATED__{name}.png", output)
        rows.append(record(prefix, "native", x, y, native, native, baseline))
        for condition in modes:
            with intervene(model, condition, oracle):
                output = model(x).float()
            row = record(prefix, condition["name"], x, y, output, native, baseline)
            row.update(kind=condition["kind"], target=condition["target"], gt_assisted=condition["kind"] == "clean_skip")
            rows.append(row)
            if save:
                save_image(folder / (condition["name"] + "__DIAGNOSTIC_ONLY.png"), output)
        counts[task] = counts.get(task, 0) + 1
        write_csv(args.output / "per_image.csv", rows)
        write_csv(args.output / "readouts.csv", readout_rows)
        boundary = position+1 == len(indices) or data.sample_ids[indices[position+1]]["de_type"] != sample["de_type"]
        write_csv(args.output / "summary.csv", summary_rows(rows, args.bootstrap if boundary else 0))
        write_csv(args.output / "readout_summary.csv", summary_rows(readout_rows, args.bootstrap if boundary else 0))
        atomic_json(args.output / "progress.json", dict(processed=position+1, total=len(indices),
                    task=task, counts=counts, elapsed_seconds=time.monotonic()-started))
        print(f"STAGE {position+1}/{len(indices)} {task} native={baseline['psnr']:.4f}dB "
              f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    atomic_json(args.output / "complete.json", dict(status="complete", no_training=True,
        images=len(indices), predictions=len(rows), readouts=len(readout_rows),
        elapsed_seconds=time.monotonic()-started))
    print(f"Stage diagnostic results: {args.output}", flush=True)


if __name__ == "__main__":
    run(parser().parse_args())
