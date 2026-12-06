#!/usr/bin/env bash
# User-launched only. No background processes or automatic training on import.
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
exec "$task_python" -u -m experiments.cross_band_kernel.run \
  --tag cross-band-kernel-4090-v1 --arm full \
  --init-ckpt ckpt/cross-band-kernel-source-afem-best26.pt \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --epochs 50 --samples-per-epoch 3072 --patch-size 192 \
  --batch-size 8 --accumulate-grad-batches 1 --num-workers 8 \
  --backbone-lr 5e-6 --retained-lr 1e-5 --new-module-lr 5e-5 \
  --fit-updates 512 --fit-eval-interval 128 --fit-lr 2e-4 \
  --precision bf16-mixed "$@"
