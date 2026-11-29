#!/usr/bin/env bash
# Diagnostic initialization only. Does NOT launch the 30-epoch restoration study.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${CART_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -m experiments.msfn_transfer "$@"
