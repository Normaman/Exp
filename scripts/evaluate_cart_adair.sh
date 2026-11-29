#!/usr/bin/env bash
set -euo pipefail

variant="${1:-cart_full}"
mode="${2:-quick}"
checkpoint="${3:-}"
if [[ -z "${checkpoint}" || ! -f "${checkpoint}" ]]; then
  echo "Usage: bash scripts/evaluate_cart_adair.sh <cart_variant> [quick|all|enhance|denoise|derain|dehaze|deblur] <checkpoint>" >&2
  exit 2
fi
case "${variant}" in
  cart_mask|cart_task|cart_full) ;;
  *) echo "Unknown CART AdaIR variant: ${variant}" >&2; exit 2 ;;
esac
case "${mode}" in
  quick) tasks=(enhance denoise derain) ;;
  all) tasks=(enhance denoise derain dehaze deblur) ;;
  enhance|denoise|derain|dehaze|deblur) tasks=("${mode}") ;;
  *) echo "Unknown evaluation mode: ${mode}" >&2; exit 2 ;;
esac

checkpoint_tag="$(basename "${checkpoint}" .ckpt)"
result_name="${variant}-${checkpoint_tag}-${mode}"
python evaluate_experiment.py \
  --ckpt "${checkpoint}" \
  --model-variant "${variant}" \
  --result-name "${result_name}" \
  --tasks "${tasks[@]}" \
  --denoise-sigmas 15 25 50 \
  --tile-size 256 \
  --tile-overlap 32 \
  --tile-tasks deblur \
  --save-images \
  --png-compress-level 1

echo "Results: experiment_results/${variant}/${result_name}"
