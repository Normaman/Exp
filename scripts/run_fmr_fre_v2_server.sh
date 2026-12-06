#!/usr/bin/env bash
# RTX4090 preset. Foreground progress + automatic console.log; never stops another job.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_fmr_fre_v2.sh \
  --tag fmr-fre-v2-4090-v1 \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --batch-size 8 --accumulate-grad-batches 1 --num-workers 8 "$@"

