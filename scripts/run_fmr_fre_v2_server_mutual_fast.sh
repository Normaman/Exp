#!/usr/bin/env bash
# Foreground, proposal only; never starts automatically when copied to the server.
# Batch24 is the best measured throughput; batch32 is optional, not a speed guarantee.
# Batch changes use separate tags. Same3072draws/epoch means fewer updates at larger batches.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
fmr_batch="${FMR_BATCH_SIZE:-24}"
case "$fmr_batch" in
  16|24|32) ;;
  *) echo "FMR_BATCH_SIZE must be16,24,or32 (tested at patch192/BF16)." >&2; exit 2 ;;
esac
exec bash scripts/run_fmr_fre_v2_server.sh \
  --tag "fmr-fre-v2-4090-b${fmr_batch}-v1" --arms mutual \
  --epochs 30 --batch-size "$fmr_batch" --accumulate-grad-batches 1 "$@"
