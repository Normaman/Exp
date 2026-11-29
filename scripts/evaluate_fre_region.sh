#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Supply --ckpt; result-name automatically defaults to best/last.
# Full GoPro by default; tiling only GoPro, all other tasks whole-image FP32.
exec "${ADAIR_PYTHON:-python}" -u -m experiments.fre_region.evaluate \
  --data-root ../data/test --output-root experiment_results/fre_region/evaluations \
  --tasks enhance denoise derain dehaze deblur --denoise-sigmas 25 \
  --seed 0 --max-images 0 --save-images --resume-evaluation \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1 "$@"
