#!/usr/bin/env bash
# Read-only, single-thread diagnostic for the CPU-only server (not training).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
if [[ -n "${ADAIR_PYTHON:-}" ]]; then
  task_python="$ADAIR_PYTHON"
elif [[ -x /root/miniconda3/bin/python ]]; then
  task_python=/root/miniconda3/bin/python
else
  task_python=python
fi
exec "$task_python" -u -m experiments.decoupled_band_recovery.diagnose_inference \
  --ckpt experiment_checkpoints/decoupled-band-v4-4090-v1-decoupled_local/last.ckpt \
  --output experiment_results/decoupled_band_recovery/diagnose-epoch20-cpu-20261203 \
  --device cpu --threads 1 "$@"
