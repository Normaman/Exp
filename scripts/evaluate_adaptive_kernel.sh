#!/usr/bin/env bash
# Both arms, best + last; full five-task FP32 test, sigma25, FULL GoPro, saved PNGs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${ADAPTIVE_KERNEL_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.adaptive_kernel.run --phase evaluate "$@"
