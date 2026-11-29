#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# --data-root may override this default. Full GoPro, sigma25, saved PNGs.
task_test_root="${ADAIR_TEST_ROOT:-../data/test}"
exec "${ADAIR_PYTHON:-python}" -u -m experiments.fre_region_v2.evaluate \
  --data-root "$task_test_root" --output-root experiment_results/fre_region_v2/evaluations \
  --tasks enhance denoise derain dehaze deblur --denoise-sigmas 25 \
  --seed 0 --max-images 0 --save-images --resume-evaluation \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1 "$@"
