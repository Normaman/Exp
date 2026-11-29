"""Exploratory held-out interventions, no optimizer and no training.

Normal vs shifted low conditioning / removed detail feedback / bypassed new
block. These interventions can cause distribution shift and do not alone prove
causal specificity. Selection-holdout images are NOT an independent test set.
"""

import argparse
import json
from pathlib import Path

import torch

from evaluate_experiment import load_checkpoint, clean_state_dict
from experiments.restoration_state.audit import select_indices, summaries
from utils.dataset_utils import TASK_NAMES, validation_group_key
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from utils.model_factory import build_model
from .runtime import setup


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-per-task", type=int, default=20)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.max_per_task < 1:
        raise ValueError("Use a positive audit sample budget")
    setup()
    torch.set_num_threads(2)
    if not args.cpu:
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    payload = load_checkpoint(args.ckpt)
    variant = payload.get("hyper_parameters", {}).get("model_variant", "")
    if not variant.startswith("cart_ablation_wavelet_") or not variant.endswith("_joint"):
        raise ValueError("Audit requires a native JOINT wavelet checkpoint")
    device = "cpu" if args.cpu else "cuda"
    model = build_model(variant).to(device).eval().requires_grad_(False)
    model.load_state_dict(clean_state_dict(payload), strict=True)
    del payload
    from train_experiment import build_parser
    from experiments.official_msfn.data import EpochDataset
    options = build_parser().parse_args([])
    options.seed, options.validation_fraction, options.patch_size = 20261013, .1, 192
    options.dataset_split = "validation"
    data = EpochDataset(options)
    indices = select_indices(data.sample_ids, args.max_per_task)
    manifest = dict(checkpoint_sha256=file_digest(args.ckpt), variant=variant, device=device,
                    max_per_task=args.max_per_task, precision="FP32", crop=192,
                    indices=indices,
                    source_sha256=protocol_digest([(p.name, file_digest(p))
                        for p in sorted(Path(__file__).parent.glob("*.py"))]),
                    split="checkpoint-selection holdout; exploratory, not independent test",
                    interventions=["shift_low", "zero_feedback", "zero_update"])
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "settings.json"
    if target.exists():
        if json.loads(target.read_text()) != manifest:
            raise RuntimeError("Audit provenance changed; use a new output directory")
        if (args.output / "complete.json").exists():
            print("Verified completed audit; no inference repeated.")
            return
    atomic_json(target, manifest)
    rows = []
    for index in indices:
        metadata, degraded, clean = data[index]
        degraded, clean = degraded[None].to(device), clean[None].to(device)
        psnr = lambda output: float(-10 * (output.clamp(0, 1).double() - clean.double()).square().mean().clamp_min(1e-12).log10())
        normal = psnr(model(degraded))
        deltas = {}
        for mode in manifest["interventions"]:
            with model.intervene(mode):
                deltas[f"normal_minus_{mode}"] = normal - psnr(model(degraded))
        sample = data.sample_ids[index]
        rows.append(dict(index=index, task=TASK_NAMES[int(metadata[1])], scene=validation_group_key(sample),
                         psnr_normal=normal, **deltas))
        # Reuse the scene-bootstrap implementation with explicit temporary
        # metric aliases; reported output keeps the actual intervention names.
        summaries_out = []
        for mode in manifest["interventions"]:
            key = f"normal_minus_{mode}"
            aliases = [{**r, "normal_minus_zero": r[key], "normal_minus_shift": r[key]} for r in rows]
            for record in summaries(aliases):
                if record["metric"] == "normal_minus_zero":
                    summaries_out.append({**record, "metric": key})
        from experiments.official_msfn.run import common
        common.write_csv_atomic(args.output / "per_image.csv", rows, list(rows[0]))
        common.write_csv_atomic(args.output / "interventions.csv", summaries_out, list(summaries_out[0]))
        print(f"AUDIT {len(rows)} {rows[-1]['task']} {deltas}", flush=True)
    atomic_json(args.output / "complete.json", dict(status="complete", images=len(rows)))


if __name__ == "__main__":
    main()
