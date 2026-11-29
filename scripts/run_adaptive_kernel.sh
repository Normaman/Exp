#!/usr/bin/env bash
# Offline: common bounded migration -> spectral replacement -> matched dynamic control.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${ADAPTIVE_KERNEL_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.adaptive_kernel.run "$@"
