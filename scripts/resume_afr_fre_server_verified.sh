#!/usr/bin/env bash
# MANUAL ONLY: unchanged training recipe, corrected prefetch/epoch ordering.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${ADAIR_CPU_THREADS:-2}"
export MKL_NUM_THREADS="${ADAIR_CPU_THREADS:-2}"
if [[ -n "${ADAIR_PYTHON:-}" ]]; then
  task_python="$ADAIR_PYTHON"
elif [[ -x /root/miniconda3/bin/python ]]; then
  task_python=/root/miniconda3/bin/python
else
  task_python=python
fi
exec "$task_python" -u -m experiments.afr_fre.verified_foreground \
  --config experiment_results/afr_fre/afr-fre-4090-v1/full/configuration.json \
  --runtime lean "$@"
