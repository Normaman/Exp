#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${CART_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -m experiments.stage_structure_audit "$@"
