#!/usr/bin/env bash
# RTX4090/reduced-data preset. Only an explicit invocation starts training.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Override invalid provider-side OMP_NUM_THREADS rather than inheriting it.
export OMP_NUM_THREADS="${ADAIR_CPU_THREADS:-2}"
export MKL_NUM_THREADS="${ADAIR_CPU_THREADS:-2}"
if [[ -n "${ADAIR_PYTHON:-}" ]]; then
  task_python="$ADAIR_PYTHON"
elif [[ -x /root/miniconda3/bin/python ]]; then
  task_python=/root/miniconda3/bin/python
else
  task_python=python
fi
exec "$task_python" -u -m experiments.afr_fre.foreground \
  --tag afr-fre-4090-v1 --arms full \
  --init-ckpt ckpt/adair5d.ckpt \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --epochs 50 --samples-per-epoch 3072 --patch-size 192 \
  --batch-size 4 --accumulate-grad-batches 2 --num-workers 8 \
  --backbone-lr 5e-6 --new-module-lr 5e-5 --precision bf16-mixed "$@"
