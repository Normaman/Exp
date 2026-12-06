#!/usr/bin/env bash
# Offline user-launched study. Default: lifting proposal only, 50 new epochs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${ADAIR_CPU_THREADS:-2}"
export MKL_NUM_THREADS="${ADAIR_CPU_THREADS:-2}"
if [[ -n "${ADAIR_PYTHON:-}" ]]; then
  task_python="$ADAIR_PYTHON"
elif [[ -x /home/ecust/miniconda3/envs/dl/bin/python ]]; then
  task_python=/home/ecust/miniconda3/envs/dl/bin/python
elif [[ -x /root/miniconda3/bin/python ]]; then
  task_python=/root/miniconda3/bin/python
else
  task_python=python
fi
exec "$task_python" -u -m experiments.lifting_recovery.run \
  --tag lifting-recovery-v1 --arms lifting --epochs 50 \
  --samples-per-epoch 3072 --patch-size 192 \
  --batch-size 2 --accumulate-grad-batches 4 --num-workers 2 \
  --backbone-lr 5e-6 --retained-lr 1e-5 --new-module-lr 5e-5 \
  --fit-updates 512 --fit-eval-interval 128 --fit-lr 2e-4 \
  --precision bf16-mixed "$@"
