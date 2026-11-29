#!/usr/bin/env bash
# Both arms, best + last; five tasks, sigma25, full GoPro, PNGs, resumable.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STAGE_ADAPTIR_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.stage_adaptir.run --phase evaluate "$@"
