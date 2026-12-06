#!/usr/bin/env bash
# 4090 preset; not GPU-memory-benchmarked for this NEW architecture yet.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_lifting_recovery.sh \
  --tag lifting-recovery-4090-v1 \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --batch-size 8 --accumulate-grad-batches 1 --num-workers 8 "$@"
