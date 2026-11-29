#!/usr/bin/env bash
# ONLY existing bottleneck RFEM+AFEM, epoch16 ->26. No original/AFEM-only queue.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${BOTTLENECK_AFEM_CONTINUE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" \
  -u -m experiments.bottleneck_afem_continue.run "$@"
