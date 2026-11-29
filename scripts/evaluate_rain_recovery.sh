#!/usr/bin/env bash
set -euo pipefail

mode="${1:-aware}"
case "${mode}" in
  aware)
    name="rain-aware-original-total70-seed20260909"
    ;;
  control)
    name="rain-control-original-total70-seed20260909"
    ;;
  *)
    echo "Usage: bash scripts/evaluate_rain_recovery.sh [aware|control]" >&2
    exit 2
    ;;
esac

python evaluate_experiment.py \
  --ckpt "experiment_checkpoints/${name}/last.ckpt" \
  --result-name "${name}-derain" \
  --tasks derain \
  --save-images
