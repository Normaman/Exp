#!/usr/bin/env bash
# FP32 public evaluation; defaults only LOL15/BSD68sigma25/Rain100L100, PNGs saved.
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
if [[ -d /root/autodl-tmp/test ]]; then
  test_root=/root/autodl-tmp/test
else
  test_root=/home/ecust/project/data/test
fi
exec "$task_python" -u -m experiments.csa_fre.evaluate \
  --data-root "${ADAIR_TEST_ROOT:-$test_root}" --output-root experiment_results/csa_fre/evaluations \
  --tasks enhance denoise derain --denoise-sigmas 25 --seed 0 \
  --max-images 0 --save-images --resume-evaluation "$@"
