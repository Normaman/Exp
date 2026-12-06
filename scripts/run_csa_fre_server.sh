#!/usr/bin/env bash
# RTX4090: fixes effective batch8. No auto launch, no VRAM-filling batch32.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_csa_fre.sh --tag csa-fre-4090-v1 \
  --train-root /root/autodl-tmp/data_reduced/Train \
  --lists-root /root/autodl-tmp/data_reduced/lists \
  --batch-size 8 --accumulate-grad-batches 1 --num-workers 8 "$@"
