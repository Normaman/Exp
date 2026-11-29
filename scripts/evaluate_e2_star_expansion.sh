#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-/home/ecust/miniconda3/envs/dl/bin/python}"
exec "$PYTHON_BIN" -u -m experiments.e2_star_expansion.run --phase evaluate "$@"
