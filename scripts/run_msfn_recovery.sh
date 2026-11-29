#!/usr/bin/env bash
# Default: 30 restoration epochs from the preserved fit12 SINGLE initialization.
# Optional matched suite: --arms fitted control random --tag single-recovery-matched-v1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${CART_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -m experiments.msfn_recovery "$@"
