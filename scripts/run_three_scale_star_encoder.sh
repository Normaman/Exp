#!/usr/bin/env bash
# Default: prepare only. Explicit --phase train starts restoration training offline.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.star_encoder_three_scale.run "$@"
