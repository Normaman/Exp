#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-/home/ecust/miniconda3/envs/dl/bin/python}"
exec "$PYTHON_BIN" -u -m experiments.rain24_removed_signal "$@"
