#!/usr/bin/env bash
# 4090 preset; no automatic training unless explicitly invoked by the user.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_fre_scale_reset_abc.sh \
  --tag fre-scale-reset-abc-4090-v2 \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --batch-size 8 --accumulate-grad-batches 1 --num-workers 8 "$@"
