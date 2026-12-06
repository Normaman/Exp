#!/usr/bin/env bash
# RTX4090 preset, same effective batch8 and 384 updates/epoch as local.
# A is a different architecture: batch8 memory/throughput must be checked.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_fre_reset_abc.sh \
  --tag fre-reset-abc-4090-v1 \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --batch-size 8 --accumulate-grad-batches 1 --num-workers 8 "$@"
