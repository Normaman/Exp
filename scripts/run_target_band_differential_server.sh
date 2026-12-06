#!/usr/bin/env bash
# RTX4090 preset. Fresh 30-epoch experiment; never stops another training job.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_target_band_differential.sh \
  --tag target-band-differential-4090-v1 \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --batch-size 8 --accumulate-grad-batches 1 --num-workers 8 "$@"
