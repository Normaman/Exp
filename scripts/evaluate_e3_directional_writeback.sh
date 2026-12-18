#!/usr/bin/env bash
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
  task_test_root=/root/autodl-tmp/test
else
  task_test_root=/home/ecust/project/data/test
fi
exec "$task_python" -u -m experiments.e3_directional_writeback.evaluate \
  --data-root "${ADAIR_TEST_ROOT:-$task_test_root}" \
  --output-root experiment_results/e3_directional_writeback/evaluations \
  --tasks enhance denoise derain dehaze --denoise-sigmas 25 \
  --seed 0 --max-images 0 --save-images --resume-evaluation "$@"
