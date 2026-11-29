#!/usr/bin/env bash
# Defaults to initialization comparison only. Formal training requires --phase train.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.star_encoder_transfer.run "$@"
