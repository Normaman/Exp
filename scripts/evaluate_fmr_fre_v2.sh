#!/usr/bin/env bash
# Example: bash scripts/evaluate_fmr_fre_v2.sh --ckpt /absolute/best.ckpt --save-images
# Defaults to full public sets including all 611 GoPro images; opt-in overrides below.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -n "${ADAIR_PYTHON:-}" ]]; then
  task_python="$ADAIR_PYTHON"
elif [[ -x /home/ecust/miniconda3/envs/dl/bin/python ]]; then
  task_python=/home/ecust/miniconda3/envs/dl/bin/python
elif [[ -x /root/miniconda3/bin/python ]]; then
  task_python=/root/miniconda3/bin/python
else
  task_python=python
fi
exec "$task_python" -u -m experiments.fmr_fre_v2.evaluate \
  --data-root "${ADAIR_TEST_ROOT:-/home/ecust/project/data/test}" \
  --output-root experiment_results/fmr_fre_v2/evaluations \
  --tasks enhance denoise derain dehaze deblur --denoise-sigmas 25 \
  --max-images 0 --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1 "$@"

