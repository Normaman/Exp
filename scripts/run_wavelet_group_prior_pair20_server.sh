#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_wavelet_group_prior_server.sh \
  --tag wavelet-group-prior-4090-pair20-v1 \
  --arms nonlinear group --epochs 20 "$@"
