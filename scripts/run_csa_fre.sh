#!/usr/bin/env bash
# User starts training; default proposal only. --arms window decomposed runs matched pair.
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
exec "$task_python" -u -m experiments.csa_fre.run --tag csa-fre-v1 \
  --arms decomposed --epochs 30 --samples-per-epoch 3072 --patch-size 192 \
  --batch-size 2 --accumulate-grad-batches 4 --num-workers 2 "$@"
