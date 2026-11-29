#!/usr/bin/env bash
# Offline-only entry point: all20 Decoder+Refinement attention blocks use TKSA.
# Trained soft-band/TKSA donor; sigma25-only five tasks, each sampled at20%.
# Default40 epochs; first4 epochs migrate new layers; constant learning rates.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u \
  -m experiments.decoder_tksa20.run "$@" --arm all --phase train
