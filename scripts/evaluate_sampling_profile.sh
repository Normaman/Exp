#!/usr/bin/env bash
set -euo pipefail

# Original AdaIR task-profile sampling model.
python evaluate_experiment.py \
  --ckpt experiment_checkpoints/sampling-profile-original-40-seed20260909/last.ckpt \
  --result-name sampling-profile-original-40-seed20260909 \
  --tasks denoise derain dehaze deblur enhance \
  --tile-size 256 \
  --tile-overlap 32 \
  --tile-tasks deblur \
  --save-images
