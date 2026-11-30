#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.structure_matching.fre3_local_aggregate.run \
  --tag fre3-local-aggregate-v1 \
  --arms control conv aggregate \
  --epochs 40 \
  "$@"
