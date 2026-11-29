#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${SPARSE_ATTENTION_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -m experiments.sparse_attention_recovery.run "$@"
