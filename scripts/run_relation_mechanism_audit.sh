#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${ADAIR_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
exec "$PYTHON_BIN" -u -m experiments.relation_mechanism_audit --resume --center-probes "$@"
