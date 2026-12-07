#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${ADAIR_CPU_THREADS:-2}"
export MKL_NUM_THREADS="${ADAIR_CPU_THREADS:-2}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ -n "${ADAIR_PYTHON:-}" ]]; then task_python="$ADAIR_PYTHON"
elif [[ -x /root/miniconda3/bin/python ]]; then task_python=/root/miniconda3/bin/python
elif [[ -x /home/ecust/miniconda3/envs/dl/bin/python ]]; then task_python=/home/ecust/miniconda3/envs/dl/bin/python
else task_python=python; fi
exec "$task_python" -u -m experiments.deformable_band_reparam_fast_v2.run \
  --config "${ADAIR_RESUME_CONFIG:-experiment_results/deformable_band_reparam/deformable-reparam-4090-v1/decoupled/configuration.json}" "$@"
