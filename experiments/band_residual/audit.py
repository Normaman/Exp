"""Holdout-crop branch interventions, including the EXISTING RGB checkpoint.

For the old three-stage RGB model only the FINAL correction is split; previous
proposals/carry/feedback remain active. This intervention is not a retrained
ablation and does not isolate the effect of the entire old RGB architecture.
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.restoration_state.audit import select_indices
from experiments.restoration_state.model import AdaIR as RGBModel, analysis, synthesis
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .model import AdaIR, join_bands, split_residual
from .runtime import VARIANTS, setup, source_paths, ROOT


def measure_components(parts, clean):
    """Per-image vectors. Ground truth is used for measurement, never forward."""
    base, coarse, detail = (parts[k].float() for k in ("base", "coarse", "detail"))
    candidates = dict(base=base, full=parts["output"].float(), coarse=base+coarse, detail=base+detail)
    result = {}
    for name, image in candidates.items():
        result[f"psnr_{name}"] = -10 * (image.clamp(0, 1)-clean).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
    result["full_minus_base"] = result["psnr_full"]-result["psnr_base"]
    result["coarse_minus_base"] = result["psnr_coarse"]-result["psnr_base"]
    result["detail_minus_base"] = result["psnr_detail"]-result["psnr_base"]
    remaining = analysis(clean-base).reshape(clean.shape[0], 3, 4, -1)
    correction = analysis(coarse+detail).reshape_as(remaining)
    for index, band in enumerate(("ll", "lh", "hl", "hh")):
        truth, pred = remaining[:, :, index], correction[:, :, index]
        result[f"{band}_remaining_mse"] = truth.square().mean((1, 2))
        result[f"{band}_update_mse_gain"] = (truth.square()-(truth-pred).square()).mean((1, 2))
        result[f"{band}_correction_rms"] = pred.square().mean((1, 2)).sqrt()
    return result


def write_reports(output, rows):
    from experiments.rgb_kba.run import write_csv_atomic
    if not rows:
        return
    write_csv_atomic(output / "per_image.csv", rows, list(rows[0]))
    fields = [key for key in rows[0] if key not in {"index", "task", "scene"}]
    summary = []
    for task in sorted({r["task"] for r in rows}):
        selected = [r for r in rows if r["task"] == task]
        summary.append(dict(task=task, samples=len(selected), **{
            key: sum(float(r[key]) for r in selected)/len(selected) for key in fields}))
    write_csv_atomic(output / "summary.csv", summary, ["task", "samples", *fields])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-per-task", type=int, default=20)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.max_per_task < 0 or args.threads < 1:
        raise ValueError("Invalid crop budget or thread count")
    setup()
    torch.set_num_threads(args.threads)
    from evaluate_experiment import clean_state_dict
    from train_experiment import build_parser
    from utils.dataset_utils import AdaIRTrainDataset, TASK_NAMES, validation_group_key
    data_args = build_parser().parse_args([])
    data_args.seed, data_args.validation_fraction, data_args.patch_size = 20261013, .1, 192
    data_args.dataset_split = "validation"
    dataset = AdaIRTrainDataset(data_args)
    indices = select_indices(dataset.sample_ids, args.max_per_task)
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    variant = payload.get("hyper_parameters", {}).get("model_variant")
    if variant != "cart_ablation_state_rgb" and variant not in VARIANTS.values():
        raise ValueError("Use the old RGB checkpoint or a native band-residual checkpoint")
    interpretation = ("Final correction only; earlier RGB feedback/carry remain active"
                      if variant == "cart_ablation_state_rgb" else "Single-scale output LL/detail branches")
    paths = [*source_paths(), *sorted((ROOT / "data_reduced/lists").rglob("*.txt"))]
    settings = dict(version=1, checkpoint_sha256=file_digest(args.ckpt), variant=variant,
        source_data_sha256=protocol_digest([(str(path), file_digest(path)) for path in paths]),
        indices=indices, seed=20261013, patch_size=192, device=args.device, precision="FP32",
        split="checkpoint-selection holdout; exploratory, not independent test", interpretation=interpretation)
    manifest = args.output / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise RuntimeError("Audit checkpoint/protocol changed; choose another output")
    if not manifest.exists() and args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Existing audit output has no settings manifest")
    rows = []
    if (args.output / "per_image.csv").is_file():
        with (args.output / "per_image.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
    done = {int(r["index"]) for r in rows}
    if len(done) != len(rows) or not done <= set(indices):
        raise RuntimeError("Invalid saved audit indices")
    atomic_json(manifest, settings)
    if done != set(indices):
        model = (RGBModel(configuration="state_rgb") if variant == "cart_ablation_state_rgb" else
                 AdaIR(configuration=variant.removeprefix("cart_ablation_")))
        model.load_state_dict(clean_state_dict(payload), strict=True)
        del payload
        model.to(args.device).eval().requires_grad_(False)
        with torch.inference_mode():
            for index in indices:
                if index in done:
                    continue
                metadata, image, clean = dataset[index]
                image, clean = image[None].to(args.device), clean[None].to(args.device)
                if variant == "cart_ablation_state_rgb":
                    output, stages = model.forward_with_stages(image)
                    raw = stages[-1]["correction"]
                    ll, details = split_residual(raw)
                    parts = dict(output=output, base=stages[-1]["before"],
                        coarse=synthesis(join_bands(ll, torch.zeros_like(details)), raw.shape[-2:]),
                        detail=synthesis(join_bands(torch.zeros_like(ll), details), raw.shape[-2:]))
                else:
                    parts = model.forward_with_components(image)
                values = measure_components(parts, clean)
                sample = dataset.sample_ids[index]
                rows.append(dict(index=index, task=TASK_NAMES[int(metadata[1])],
                    scene=str(validation_group_key(sample)), **{k: float(v[0]) for k, v in values.items()}))
                write_reports(args.output, rows)
                print(f"{len(rows)}/{len(indices)} {rows[-1]['task']} full-minus-base={rows[-1]['full_minus_base']:+.4f}", flush=True)
    write_reports(args.output, rows)
    atomic_json(args.output / "complete.json", dict(status="complete", samples=len(rows)))
    print(f"{interpretation}\nAudit: {args.output}", flush=True)


if __name__ == "__main__":
    main()
