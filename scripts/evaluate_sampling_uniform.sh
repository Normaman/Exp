#!/usr/bin/env bash
set -euo pipefail

# Five restoration-family uniform sampling model.
python evaluate_experiment.py \
  --ckpt experiment_checkpoints/sampling-uniform-original-40-seed20260909/last.ckpt \
  --result-name sampling-uniform-original-40-seed20260909 \
  --tasks denoise derain dehaze deblur enhance \
  --tile-size 256 \
  --tile-overlap 32 \
  --tile-tasks deblur \
  --save-images
