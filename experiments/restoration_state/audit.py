"""Held-out stage/feedback diagnostics. Never supplies GT to model.forward."""

import argparse
import csv
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from .model import ARMS
from .objective import stage_metrics
from .runtime import setup
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest


def select_indices(samples, maximum):
    result = []
    for task in range(7):
        indices = [i for i, sample in enumerate(samples) if sample["de_type"] == task]
        indices.sort(key=lambda i: hashlib.sha256(
            str(samples[i]["clean_id"]).encode()).hexdigest())
        result += indices[:maximum] if maximum else indices
    return result


def write_rows(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summaries(rows):
    result = []
    rng = np.random.default_rng(1401)
    for task in sorted({row["task"] for row in rows}):
        records = [row for row in rows if row["task"] == task]
        for metric in ("psnr_normal", "normal_minus_zero", "normal_minus_shift"):
            # Group by underlying scene, not patches or noise realizations.
            scenes = {}
            for row in records:
                scenes.setdefault(row["scene"], []).append(float(row[metric]))
            values = np.array([np.mean(v) for v in scenes.values()])
            ci = np.quantile(values[rng.integers(len(values), size=(2000, len(values)))].mean(1),
                             [.025, .975]) if len(values) >= 3 else (None, None)
            result.append(dict(task=task, metric=metric, mean=float(values.mean()),
                               ci_low=ci[0], ci_high=ci[1], scenes=len(values)))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-per-task", type=int, default=20)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.max_per_task < 0 or args.threads < 1:
        raise ValueError("Invalid diagnostic budget")
    setup()
    torch.set_num_threads(args.threads)
    from evaluate_experiment import load_checkpoint, clean_state_dict
    from train_experiment import build_parser
    from utils.model_factory import build_model
    from utils.dataset_utils import AdaIRTrainDataset, TASK_NAMES, validation_group_key
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    payload = load_checkpoint(args.ckpt)
    variant = payload["hyper_parameters"]["model_variant"]
    if variant.removeprefix("cart_ablation_state_") not in ARMS[1:]:
        raise ValueError("Stage audit needs a progressive restoration-state checkpoint")
    data_args = build_parser().parse_args([])
    data_args.seed, data_args.validation_fraction, data_args.patch_size = 20261013, .1, 192
    data_args.dataset_split = "validation"
    dataset = AdaIRTrainDataset(data_args)
    indices = select_indices(dataset.sample_ids, args.max_per_task)
    paths = [*sorted(Path(__file__).parent.glob("*.py")),
             *sorted(Path("net").glob("*.py")), *sorted(Path("utils").glob("*.py")),
             *sorted(Path("data_reduced/lists").rglob("*.txt")), Path("train_experiment.py")]
    settings = dict(version=1, checkpoint_sha256=file_digest(args.ckpt), variant=variant,
                    source_data_sha256=protocol_digest([(str(p), file_digest(p)) for p in paths]),
                    indices=indices, patch_size=192, seed=20261013, device=device,
                    precision="FP32", interventions=["zero", "spatial_shift"],
                    split="checkpoint-selection holdout; exploratory, not independent test",
                    note="Interventions are distribution shifts, not proof of causal specificity.")
    manifest = args.output / "settings.json"
    rows_path = args.output / "per_image.csv"
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            raise RuntimeError("Audit configuration changed; choose a new output directory")
        rows = []
        if rows_path.exists():
            with rows_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
        if len({int(r["index"]) for r in rows}) != len(rows) or not {int(r["index"]) for r in rows} <= set(indices):
            raise RuntimeError("Invalid saved audit sample IDs")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise RuntimeError("Cannot adopt audit output without settings")
        atomic_json(manifest, settings)
        rows = []
    done = {int(row["index"]) for row in rows}
    if done != set(indices):
        model = build_model(variant).to(device).eval().requires_grad_(False)
        model.load_state_dict(clean_state_dict(payload), strict=True)
        del payload
        for index in indices:
            if index in done:
                continue
            metadata, degraded, clean = dataset[index]
            degraded, clean = degraded[None].to(device), clean[None].to(device)
            output, stages = model.forward_with_stages(degraded)
            values = stage_metrics(stages, clean)
            psnr = lambda x: float(-10 * (x.clamp(0, 1).double() - clean.double()).square().mean().clamp_min(1e-12).log10())
            normal = psnr(output)
            zero = psnr(model.forward_with_stages(degraded, "zero")[0])
            shift = psnr(model.forward_with_stages(degraded, "spatial_shift")[0])
            sample = dataset.sample_ids[index]
            rows.append(dict(index=index, task=TASK_NAMES[int(metadata[1])],
                             scene=str(validation_group_key(sample)), psnr_normal=normal,
                             normal_minus_zero=normal-zero, normal_minus_shift=normal-shift,
                             **{key: float(value[0]) for key, value in values.items()}))
            write_rows(rows_path, rows)
            print(f"AUDIT {len(rows)}/{len(indices)} {TASK_NAMES[int(metadata[1])]} "
                  f"normal-zero={normal-zero:+.5f}dB", flush=True)
    write_rows(args.output / "feedback_summary.csv", summaries(rows))
    atomic_json(args.output / "complete.json", dict(status="complete", num_images=len(rows)))


if __name__ == "__main__":
    main()
