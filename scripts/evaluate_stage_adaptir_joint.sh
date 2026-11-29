#!/usr/bin/env bash
# Default spectral best + last, full GoPro611, five tasks/sigma25, saved PNGs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STAGE_ADAPTIR_JOINT_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.stage_adaptir_joint.run --phase evaluate "$@"
