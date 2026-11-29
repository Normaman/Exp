#!/usr/bin/env bash
# Offline: identity audit -> RFEM+AFEM -> AFEM-only. All original Fre retained.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${BOTTLENECK_AFEM_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.bottleneck_afem.run "$@"
