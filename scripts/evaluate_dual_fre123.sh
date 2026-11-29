#!/usr/bin/env bash
# Evaluate only the three-scale dual spatial-frequency experiment.
# The trained soft-band + single-TKSA carrier has already been evaluated.
# Usage: bash scripts/evaluate_dual_fre123.sh [best|last|both]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

selection="${1:-both}"
if (($#)); then shift; fi
case "$selection" in
  best|last|both) ;;
  *) echo "Usage: $0 [best|last|both] [evaluation options...]" >&2; exit 2 ;;
esac

python_bin="${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
checkpoint_dir="experiment_checkpoints/dual-fre123-s25-v1-dual-40-seed20261013"
result_root="experiment_results/spatial_frequency/dual-fre123-s25-v1/evaluations"
tasks=(enhance denoise derain dehaze deblur)

run_eval() {
  local checkpoint="$1" name="$2"
  shift 2
  "$python_bin" -u -m experiments.spatial_frequency.evaluate \
    --ckpt "$checkpoint" \
    --data-root /home/ecust/project/data/test \
    --output-root "$result_root" \
    --result-name "$name" \
    --tasks "${tasks[@]}" \
    --denoise-sigmas 25 \
    --seed 0 --max-images 0 \
    --save-images --resume-evaluation \
    --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1 \
    "$@"
}

if [[ ! -f "$checkpoint_dir/last.ckpt" ]]; then
  echo "Missing dual-fusion checkpoint: $checkpoint_dir/last.ckpt" >&2
  exit 1
fi

if [[ "$selection" == last || "$selection" == both ]]; then
  run_eval "$checkpoint_dir/last.ckpt" dual-fre123-last-full-test "$@"
fi
if [[ "$selection" == best || "$selection" == both ]]; then
  best_checkpoint="$(find "$checkpoint_dir" -maxdepth 1 -type f -name 'best-balanced-*.ckpt' -print -quit)"
  if [[ -z "$best_checkpoint" ]]; then
    echo "No fully migrated validation-best checkpoint found under $checkpoint_dir" >&2
    exit 1
  fi
  run_eval "$best_checkpoint" dual-fre123-best-full-test "$@"
fi

echo "Metrics and restored PNGs: $result_root/cart_ablation_spatial_frequency_dual/"
