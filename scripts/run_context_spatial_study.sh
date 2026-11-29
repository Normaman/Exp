#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${CONTEXT_SPATIAL_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -m experiments.context_spatial.run "$@"
