#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_wavelet_group_prior.sh --tag wavelet-group-prior-4090-v1 \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --batch-size 8 --accumulate-grad-batches 1 --num-workers 8 "$@"
