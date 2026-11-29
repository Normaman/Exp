#!/usr/bin/env bash
set -euo pipefail

mode="${1:-quick}"
case "${mode}" in
  quick)
    tasks=(enhance denoise derain)
    ;;
  all)
    tasks=(enhance denoise derain dehaze deblur)
    ;;
  enhance|denoise|derain|dehaze|deblur)
    tasks=("${mode}")
    ;;
  *)
    echo "Usage: bash scripts/evaluate_official_baseline.sh [quick|all|enhance|denoise|derain|dehaze|deblur]" >&2
    exit 2
    ;;
esac

python evaluate_experiment.py \
  --ckpt ckpt/adair5d.ckpt \
  --model-variant original \
  --result-name "official-adair5d-${mode}" \
  --tasks "${tasks[@]}" \
  --tile-size 256 \
  --tile-overlap 32 \
  --tile-tasks deblur \
  --save-images \
  --png-compress-level 1
