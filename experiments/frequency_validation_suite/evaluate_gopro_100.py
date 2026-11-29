"""Paired first-100 GoPro evaluation for the selected frequency checkpoint."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from evaluate_experiment import build_parser, write_csv
from scripts.run_frequency_validation_suite import evaluation_arguments
from utils.evaluation_progress import atomic_json, evaluation_protocol, file_digest, protocol_digest


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / "experiment_results/frequency_validation_suite/freq-expert-ablation1-ampfix/best_decoder_latent_frequency_test/gopro_first100"
    data_root = Path("/home/ecust/project/data/test")
    selected = Path("experiment_checkpoints/cart-freq-expert-ablation1-ampfix-decoder_latent-frequency-15-seed20261013/best-macro-009-0.0823.ckpt")
    selected = (root / selected).resolve()
    dataset = ("deblur_gopro", "deblur", "deblur/gopro/input", None)
    models = [
        dict(id="official", variant="original_exact", checkpoint=root / "ckpt/adair5d.ckpt"),
        dict(id="selected", variant="cart_ablation_frequency", checkpoint=selected),
    ]
    output.mkdir(parents=True, exist_ok=True)
    # Limit both sides to the same deterministic first 100 images.
    for model in models:
        args, command = evaluation_arguments(root, output, model, dataset, data_root)
        args.max_images = 100
        command[command.index("--max-images") + 1] = "100"
        variant = model["variant"]
        protocol = evaluation_protocol(args, variant)
        directory = args.output_root / variant / args.result_name
        manifest = directory / "evaluation_manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise RuntimeError(f"Existing result protocol differs: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            atomic_json(manifest, protocol)
        rows_file = directory / "per_image_metrics.csv"
        rows = list(csv.DictReader(rows_file.open(newline=""))) if rows_file.exists() else []
        # Reuse valid official full-run rows for the identical first 67 images.
        if model["id"] == "official" and len(rows) < 100:
            full = root / "experiment_results/frequency_validation_suite/freq-expert-ablation1-ampfix/best_decoder_latent_frequency_test/evaluations/original_exact/official--deblur_gopro/per_image_metrics.csv"
            old = list(csv.DictReader(full.open(newline=""))) if full.exists() else []
            if old:
                rows = old[:100]
                write_csv(rows_file, rows, ["dataset", "input", "target", "restored", "psnr", "ssim"])
        expected_count = min(100, len(list((data_root / dataset[2]).glob("*"))))
        if len(rows) >= expected_count:
            print(f"Already have {model['id']} n={len(rows)}", flush=True)
            continue
        print("EVAL " + " ".join(command), flush=True)
        subprocess.run(command, cwd=root, check=True)

    summaries = []
    for model in models:
        _, _ = evaluation_arguments(root, output, model, dataset, data_root)
        path = output / "evaluations" / model["variant"] / f"{model['id']}--deblur_gopro" / "summary_metrics.csv"
        with path.open(newline="") as handle:
            summaries.extend(dict(model=model["id"], **row) for row in csv.DictReader(handle))
    write_csv(output / "gopro_first100_metrics.csv", summaries, ["model", "dataset", "num_images", "psnr", "ssim"])
    by_model = {row["model"]: row for row in summaries}
    comparison = dict(comparison="selected_minus_official", dataset="deblur_gopro_first100",
                      num_images=by_model["selected"]["num_images"],
                      psnr_delta=float(by_model["selected"]["psnr"]) - float(by_model["official"]["psnr"]),
                      ssim_delta=float(by_model["selected"]["ssim"]) - float(by_model["official"]["ssim"]))
    write_csv(output / "gopro_first100_comparison.csv", [comparison], list(comparison))
    atomic_json(output / "complete.json", dict(status="complete", num_images=100, comparison=comparison))
    print(f"DONE {comparison}", flush=True)


if __name__ == "__main__":
    main()
