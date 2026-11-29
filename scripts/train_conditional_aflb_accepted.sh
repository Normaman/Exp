#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Formal B/E training ONLY from the explicitly approved, saved step1024 fit.
# Fresh run tag; old failed reports/checkpoints are never modified or resumed.
exec bash scripts/run_conditional_aflb_be.sh \
  --tag conditional-aflb-be-accepted1024-v1 \
  --accepted-preparation experiment_results/conditional_aflb_acceptance/transfer-v2-step1024.ckpt \
  --train-after-prepare \
  "$@"
