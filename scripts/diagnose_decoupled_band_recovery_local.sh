#!/usr/bin/env bash
# Same exact server validation crops, FP32 inference on the local GPU; no training.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
task_python="${ADAIR_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
exec "$task_python" -u -m experiments.decoupled_band_recovery.diagnose_inference \
  --ckpt ckpt/server-v4-20261203/model.ckpt \
  --phase7-ckpt experiment_results/coherent_band_recovery/diagnose-local-paused-v1/inputs/phase7.ckpt \
  --source-backbone ckpt/best-macro-060-0.0269.ckpt \
  --lists-root data_reduced/lists \
  --samples-bundle ckpt/server-v4-20261203/samples.pt \
  --output experiment_results/decoupled_band_recovery/diagnose-epoch20-local-gpu-20261203 \
  --device cuda --threads 2 "$@"
