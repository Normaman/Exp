#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${CART_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
CKPT="experiment_checkpoints/state-restoration-state-v1-memfix-baseline-15-seed20261013/best-macro-012-0.0789.ckpt"
DATA_ROOT="/home/ecust/project/data/test"
OUTPUT="experiment_results/restoration_state/restoration-state-v1-memfix/baseline_test"
GOPRO_ROOT="experiment_results/restoration_state/restoration-state-v1-memfix/best_rgb_test/sample_data"
GOPRO_MANIFEST="experiment_results/restoration_state/restoration-state-v1-memfix/best_rgb_test/gopro_sample_manifest.json"
SEED=20261020

if [[ ! -f "$CKPT" ]]; then
  echo "Missing baseline checkpoint: $CKPT" >&2
  exit 2
fi
if [[ ! -f "$GOPRO_MANIFEST" || ! -d "$GOPRO_ROOT/deblur/gopro/input" ]]; then
  echo "Missing the established random-100 GoPro sample. Run the rgb test setup first." >&2
  exit 2
fi
"$PYTHON" - "$GOPRO_MANIFEST" "$GOPRO_ROOT" "$SEED" <<'PY'
import json
import sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text())
root = Path(sys.argv[2]) / "deblur/gopro"
if manifest.get("seed") != int(sys.argv[3]) or manifest.get("num_images") != 100 or len(manifest.get("samples", [])) != 100:
    raise SystemExit("GoPro sample manifest is not the expected seed-20261020 random-100 set")
for folder in ("input", "target"):
    if len(list((root / folder).iterdir())) != 100:
        raise SystemExit(f"Expected exactly 100 GoPro files in {root / folder}")
PY

echo "Baseline checkpoint: $CKPT"
echo "GoPro sample: seed=$SEED, 100 images; same sample used for the rgb test"
echo "Outputs: $OUTPUT"

# Complete paired tests except GoPro (the established random-100 subset is below).
"$PYTHON" -m experiments.restoration_state.evaluate \
  --ckpt "$CKPT" \
  --model-variant cart_ablation_state_baseline \
  --data-root "$DATA_ROOT" \
  --output-root "$OUTPUT/evaluations" \
  --result-name baseline--standard_tasks \
  --tasks enhance denoise derain dehaze \
  --seed 0 --max-images 0 --save-images --resume-evaluation

# GoPro is much slower at full resolution; keep the already-established paired random-100 protocol.
"$PYTHON" -m experiments.restoration_state.evaluate \
  --ckpt "$CKPT" \
  --model-variant cart_ablation_state_baseline \
  --data-root "$GOPRO_ROOT" \
  --output-root "$OUTPUT/evaluations" \
  --result-name baseline--deblur_gopro_random100_seed"$SEED" \
  --tasks deblur \
  --seed 0 --max-images 0 --save-images --resume-evaluation \
  --tile-size 256 --tile-overlap 32 --tile-batch-size 1 --tile-tasks deblur

# Assemble same-protocol summaries and paired deltas against the existing official and rgb runs.
"$PYTHON" - "$OUTPUT" "$SEED" <<'PY'
import csv
import sys
from pathlib import Path

output = Path(sys.argv[1])
seed = sys.argv[2]
root = Path.cwd()
evals = output / "evaluations"
rgb_evals = root / "experiment_results/restoration_state/restoration-state-v1-memfix/best_rgb_test/evaluations"
official_gopro = root / "experiment_results/frequency_validation_suite/freq-expert-ablation1-ampfix/best_decoder_latent_frequency_test/gopro_random100_seed20261020/evaluations/original_exact/official--deblur_gopro_random100_seed20261020/per_image_metrics.csv"

standard = ("enhance_lol", "denoise_bsd68_sigma15", "denoise_bsd68_sigma25",
            "denoise_bsd68_sigma50", "derain_rain100l", "dehaze_sots")
all_conditions = (*standard, "deblur_gopro_random100")
model_dirs = {
    "official": (root / "experiment_results/restoration_state/restoration-state-v1-memfix/best_rgb_test/evaluations/original_exact/official--standard_tasks/summary_metrics.csv", None),
    "rgb": (rgb_evals / "cart_ablation_state_rgb/selected--standard_tasks/summary_metrics.csv",
            rgb_evals / "cart_ablation_state_rgb/selected--deblur_gopro_random100_seed20261020/per_image_metrics.csv"),
    "baseline": (evals / "cart_ablation_state_baseline/baseline--standard_tasks/summary_metrics.csv",
                 evals / f"cart_ablation_state_baseline/baseline--deblur_gopro_random100_seed{seed}/per_image_metrics.csv"),
}

def read_summary(path):
    with Path(path).open(newline="") as handle:
        return {r["dataset"]: (float(r["psnr"]), float(r["ssim"]), int(r["num_images"]))
                for r in csv.DictReader(handle) if r["dataset"] != "macro_average"}

def read_per_image(path):
    with Path(path).open(newline="") as handle:
        return {Path(r["input"]).name: (float(r["psnr"]), float(r["ssim"]))
                for r in csv.DictReader(handle)}

records = {name: read_summary(paths[0]) for name, paths in model_dirs.items()}
official_unique = read_per_image(official_gopro)
if len(official_unique) != 100:
    raise RuntimeError(f"Expected 100 unique official GoPro images; found {len(official_unique)}")
records["official"]["deblur_gopro_random100"] = (
    sum(v[0] for v in official_unique.values()) / 100,
    sum(v[1] for v in official_unique.values()) / 100, 100)

for model in ("rgb", "baseline"):
    images = read_per_image(model_dirs[model][1])
    if len(images) != 100:
        raise RuntimeError(f"Expected 100 GoPro images for {model}; found {len(images)}")
    records[model]["deblur_gopro_random100"] = (
        sum(v[0] for v in images.values()) / 100,
        sum(v[1] for v in images.values()) / 100, 100)

metrics = []
for model, datasets in records.items():
    for dataset in all_conditions:
        psnr, ssim, n = datasets[dataset]
        metrics.append(dict(model=model, dataset=dataset, num_images=n,
                            psnr=f"{psnr:.6f}", ssim=f"{ssim:.6f}"))
    macro_psnr = sum(datasets[d][0] for d in all_conditions) / len(all_conditions)
    macro_ssim = sum(datasets[d][1] for d in all_conditions) / len(all_conditions)
    metrics.append(dict(model=model, dataset="seven_condition_macro", num_images="",
                        psnr=f"{macro_psnr:.6f}", ssim=f"{macro_ssim:.6f}"))

comparisons = []
for left, right in (("baseline", "official"), ("rgb", "baseline")):
    for dataset in all_conditions:
        a, b = records[left][dataset], records[right][dataset]
        comparisons.append(dict(comparison=f"{left}_minus_{right}", dataset=dataset,
                                num_images=b[2], psnr_delta=f"{a[0]-b[0]:+.6f}",
                                ssim_delta=f"{a[1]-b[1]:+.6f}"))
    a = sum(records[left][d][0] for d in all_conditions) / len(all_conditions)
    b = sum(records[right][d][0] for d in all_conditions) / len(all_conditions)
    sa = sum(records[left][d][1] for d in all_conditions) / len(all_conditions)
    sb = sum(records[right][d][1] for d in all_conditions) / len(all_conditions)
    comparisons.append(dict(comparison=f"{left}_minus_{right}", dataset="seven_condition_macro",
                            num_images="", psnr_delta=f"{a-b:+.6f}", ssim_delta=f"{sa-sb:+.6f}"))

def write(path, rows, fields):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

write(output / "test_metrics.csv", metrics, ["model", "dataset", "num_images", "psnr", "ssim"])
write(output / "comparisons.csv", comparisons,
      ["comparison", "dataset", "num_images", "psnr_delta", "ssim_delta"])
print(f"Wrote {output / 'test_metrics.csv'} and {output / 'comparisons.csv'}")
PY
