#!/usr/bin/env bash
# Best + last for both arms; five tasks, sigma25, FULL GoPro, PNGs, FP32 RGB.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${BOTTLENECK_AFEM_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.bottleneck_afem.run --phase evaluate "$@"
