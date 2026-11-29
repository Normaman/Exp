#!/usr/bin/env bash
# Direct GT training from the embedded FIT BEST. Default ONLY spectral arm.
# No teacher fitting, no baseline training, no automatic control experiment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STAGE_ADAPTIR_JOINT_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.stage_adaptir_joint.run "$@"
