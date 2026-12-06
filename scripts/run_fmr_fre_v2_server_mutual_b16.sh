#!/usr/bin/env bash
# Proposal only. Batch16 is close to batch24 throughput with more optimizer updates per epoch.
# Fresh tag: do not mix this effective-batch16 run with the stopped batch8 control.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_fmr_fre_v2_server.sh \
  --tag fmr-fre-v2-4090-b16-v1 --arms mutual \
  --epochs 30 --batch-size 16 --accumulate-grad-batches 1 "$@"
