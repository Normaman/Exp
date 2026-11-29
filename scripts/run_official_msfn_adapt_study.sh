#!/usr/bin/env bash
# Higher-adaptation pilot; leave the conservative study and its checkpoints intact.
# All three arms restart from official AdaIR weights under a separate experiment tag.
# Train each arm for 30 total epochs, starting from official weights (not 15+30).
# Peak LRs: backbone 2e-6, frequency 5e-6, new FFNs 5e-5.
# Keep 384-update warmup; stretch cosine decay across the full 30-epoch budget.
# Sampling, unfreezing, batches per epoch and PNG evaluation stay unchanged.
# Extra CLI options (e.g. --dry-run or --phase train) are forwarded to the runner.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_official_msfn_study.sh \
  --tag official-msfn-v1-b2-adapt-30ep \
  --epochs 30 \
  --backbone-lr 2e-6 \
  --lr 5e-6 \
  --replacement-lr 5e-5 \
  "$@"
