#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
checkpoint="${1:?Usage: bash scripts/evaluate_afr_fre.sh checkpoint.ckpt [evaluation options]}"
shift
if [[ -n "${ADAIR_PYTHON:-}" ]]; then
  task_python="$ADAIR_PYTHON"
elif [[ -x /home/ecust/miniconda3/envs/dl/bin/python ]]; then
  task_python=/home/ecust/miniconda3/envs/dl/bin/python
elif [[ -x /root/miniconda3/bin/python ]]; then
  task_python=/root/miniconda3/bin/python
else
  task_python=python
fi
exec "$task_python" -u -m experiments.afr_fre.evaluate \
  --ckpt "$checkpoint" --data-root "${ADAIR_TEST_ROOT:-/home/ecust/project/data/test}" \
  --output-root experiment_results/afr_fre/evaluations \
  --tasks enhance denoise derain dehaze deblur --denoise-sigmas 25 \
  --seed 0 --max-images 0 --save-images --resume-evaluation \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1 "$@"
