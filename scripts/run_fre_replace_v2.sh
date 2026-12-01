#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

if [[ -n "${ADAIR_PYTHON:-}" ]]; then
  task_python="$ADAIR_PYTHON"
elif [[ -x /root/miniconda3/bin/python ]]; then
  task_python=/root/miniconda3/bin/python
elif [[ -x /home/ecust/miniconda3/envs/dl/bin/python ]]; then
  task_python=/home/ecust/miniconda3/envs/dl/bin/python
else
  task_python=python
fi
exec "$task_python" -u -m experiments.local_band_transfer_v2.run "$@"
