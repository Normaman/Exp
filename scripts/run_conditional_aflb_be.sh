#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Small-data matched TRANSFER screening. No training is launched by editing this file.
# Common B-style fitting happens once, then B/E start from exactly the same function.
exec "${ADAIR_PYTHON:-python}" -u -m experiments.conditional_aflb.run \
  --tag conditional-aflb-be-transfer-v2 \
  --train-root data_reduced/Train \
  --max-train-samples 3072 \
  --init-backbone ckpt/adair5d.ckpt \
  --arms unconditioned joint \
  --epochs 20 --schedule constant --warmup-epochs 0 \
  --lr 2e-5 --backbone-lr 2e-6 --new-module-lr 2e-5 \
  --fit-steps 1024 --fit-every 128 --fit-lr 2e-4 --fit-feature-weight .05 --fit-tolerance .15 \
  --validation-fraction .1 --seed 20261013 \
  --batch-size 2 --accumulate 4 --patch-size 128 --num-workers 2 \
  --audit-per-task 8 \
  --prepare-only \
  "$@"
