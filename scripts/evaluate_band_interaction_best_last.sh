#!/usr/bin/env bash
# Evaluate both validation-best and latest complete epoch, saving images separately.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u \
  -m experiments.evaluate_band_interaction_pair "$@"
