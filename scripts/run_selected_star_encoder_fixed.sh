#!/usr/bin/env bash
# Preserve the signed selected experiment; fix validation startup argument parsing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.star_encoder_startup_fix selected "$@"
