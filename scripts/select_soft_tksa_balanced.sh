#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "${SOFT_TKSA_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.balanced_checkpoint_selection "$@"
