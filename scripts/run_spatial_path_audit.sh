#!/usr/bin/env bash
# Frozen-checkpoint diagnostics only: no training or optimizer updates.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${SPATIAL_AUDIT_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" \
  -m experiments.spatial_path_audit "$@"
