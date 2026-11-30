#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

# Train only the proposed aggregate arm. The repeated-AdaIR control and the
# convolution control are intentionally excluded from this final-run script.
exec "${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u \
  -m experiments.structure_matching.fre3_local_aggregate.run \
  --tag fre3-local-aggregate-final-v1 \
  --arms aggregate \
  --epochs 40 \
  "$@"
