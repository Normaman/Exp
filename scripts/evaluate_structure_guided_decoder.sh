#!/usr/bin/env bash
# Defaults: native best + last, five tasks, FULL GoPro, FP32 and saved PNGs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.structure_guided_decoder.run --phase evaluate "$@"
