"""Paired deterministic random-100 GoPro test for two checkpoints."""

import csv
import random
import subprocess
import sys
from pathlib import Path

from evaluate_experiment import build_parser, image_paths, write_csv
from utils.evaluation_progress import atomic_json, protocol_digest


def main():
    root = Path(__file__).resolve().parents[2]
    source = Path("/home/ecust/project/data/test/deblur/gopro")
    output = root / "experiment_results/frequency_validation_suite/freq-expert-ablation1-ampfix/best_decoder_latent_frequency_test/gopro_random100_seed20261020"
    sample_root = output / "sample_data"
    seed = 20261020
    all_inputs = image_paths(source / "input")
    if len(all_inputs) < 100:
        raise RuntimeError(f"Expected >=100 GoPro images, found {len(all_inputs)}")
    rng = random.Random(seed)
    sampled = sorted(rng.sample(all_inputs, 100), key=lambda p: p.name)

    # Isolate a reproducible 100-pair test root using symlinks; source data stays untouched.
    for subset in ("input", "target"):
        (sample_root / "deblur/gopro" / subset).mkdir(parents=True, exist_ok=True)
    mapping = []
    for inp in sampled:
        target = source / "target" / inp.name
        if not target.is_file():
            raise FileNotFoundError(target)
        for subset, original in (("input", inp), ("target", target)):
            link = sample_root / "deblur/gopro" / subset / original.name
            if link.is_symlink() and link.resolve() != original.resolve():
                raise RuntimeError(f"Unexpected existing symlink: {link}")
            if not link.exists():
                link.symlink_to(original.resolve())
        mapping.append(dict(input=str(inp), target=str(target)))
    sample_manifest = dict(seed=seed, num_images=len(sampled), samples=mapping,
                          source_inventory_sha256=protocol_digest([
                              (str(p), p.stat().st_size, p.stat().st_mtime_ns)
                              for pair in mapping for p in (Path(pair["input"]), Path(pair["target"]))
                          ]))
    atomic_json(output / "sample_manifest.json", sample_manifest)

    models = [
        ("official", "original_exact", root / "ckpt/adair5d.ckpt"),
        ("selected", "cart_ablation_frequency", root / "experiment_checkpoints/cart-freq-expert-ablation1-ampfix-decoder_latent-frequency-15-seed20261013/best-macro-009-0.0823.ckpt"),
    ]
    result_rows = []
    for model_id, variant, checkpoint in models:
        result_name = f"{model_id}--deblur_gopro_random100_seed{seed}"
        # Keep runner arguments explicit (no passthrough CLI arguments).
        command = [sys.executable, str(root / "evaluate_experiment.py"),
                   "--ckpt", str(checkpoint), "--model-variant", variant,
                   "--data-root", str(sample_root), "--output-root", str(output / "evaluations"),
                   "--result-name", result_name, "--tasks", "deblur", "--seed", "0",
                   "--max-images", "0", "--save-images", "--resume-evaluation",
                   "--tile-size", "256", "--tile-overlap", "32", "--tile-batch-size", "1",
                   "--tile-tasks", "deblur"]
        print(f"EVAL {model_id} n=100 seed={seed}", flush=True)
        subprocess.run(command, cwd=root, check=True)
        summary_path = output / "evaluations" / variant / result_name / "summary_metrics.csv"
        with summary_path.open(newline="") as handle:
            result_rows.extend(dict(model=model_id, **row) for row in csv.DictReader(handle))

    write_csv(output / "gopro_random100_metrics.csv", result_rows,
              ["model", "dataset", "num_images", "psnr", "ssim"])
    by_model = {row["model"]: row for row in result_rows}
    comparison = dict(comparison="selected_minus_official", dataset="deblur_gopro_random100",
                      sample_seed=seed, num_images=100,
                      psnr_delta=float(by_model["selected"]["psnr"]) - float(by_model["official"]["psnr"]),
                      ssim_delta=float(by_model["selected"]["ssim"]) - float(by_model["official"]["ssim"]))
    write_csv(output / "gopro_random100_comparison.csv", [comparison], list(comparison))
    atomic_json(output / "complete.json", dict(status="complete", comparison=comparison))
    print(f"DONE {comparison}", flush=True)


if __name__ == "__main__":
    main()
