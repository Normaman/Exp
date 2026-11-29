#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${SOFT_TKSA_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -u -m experiments.soft_tksa_extension.run "$@"
