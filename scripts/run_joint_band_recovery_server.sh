#!/usr/bin/env bash
# RTX4090 single-proposal preset; new architecture not GPU-memory-benchmarked.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_joint_band_recovery.sh \
  --tag joint-band-recovery-4090-v1 \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --batch-size 8 --accumulate-grad-batches 1 --num-workers 8 "$@"
