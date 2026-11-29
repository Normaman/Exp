#!/usr/bin/env bash
set -euo pipefail

variant="${1:-cart_full}"
case "${variant}" in
  cart_mask|cart_task|cart_full) ;;
  *) echo "Usage: bash scripts/run_cart_adair.sh [cart_mask|cart_task|cart_full]" >&2; exit 2 ;;
esac

# All ablations initialize from the same official AdaIR checkpoint.
# With --freeze-backbone, only the soft-band cutoff and the selected new
# conditioning modules are trained, isolating their contribution.
python train_experiment.py \
  --model-variant "${variant}" \
  --init-backbone ckpt/adair5d.ckpt \
  --reference-backbone ckpt/adair5d.ckpt \
  --run-name "${variant}-reduced-uniform-frozen-18-seed20261013" \
  --seed 20261013 \
  --sampling-strategy uniform_restoration \
  --epochs 18 \
  --warmup-epochs 2 \
  --warmup-start-lr 5e-6 \
  --lr 2e-7 \
  --new-module-lr 2e-5 \
  --samples-per-epoch 3072 \
  --batch-size 2 \
  --accumulate-grad-batches 4 \
  --patch-size 192 \
  --cart-task-weight 0.01 \
  --freeze-backbone \
  --validation-fraction 0.10 \
  --validation-batch-size 2 \
  --validation-regression-penalty 2.0 \
  --check-val-every-n-epoch 1 \
  --checkpoint-every 3
