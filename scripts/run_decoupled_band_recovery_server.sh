#!/usr/bin/env bash
# RTX4090 preset. Explicit invocation trains; --dry-run/--preflight-only do not.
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
exec "$task_python" -u -m experiments.decoupled_band_recovery.run \
  --tag decoupled-band-v4-4090-v1 \
  --arms coupled_local decoupled_shared decoupled_local \
  --init-ckpt ckpt/decoupled-band-v4/phase7.ckpt \
  --source-backbone experiment_checkpoints/fre-replace-v2-unfreeze-all-uniform5e6-v1/best-macro-060-0.0269.ckpt \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --epochs 20 --samples-per-epoch 3072 --patch-size 192 \
  --batch-size 4 --accumulate-grad-batches 2 --num-workers 8 \
  --lr 5e-6 --new-module-lr 5e-5 --row-chunk 8 \
  "$@"
