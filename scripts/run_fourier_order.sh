#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${ADAIR_PYTHON:-python}"
INIT_CKPT="${ADAIR_INIT_CKPT:-ckpt/adair5d.ckpt}"
EPOCHS="${ADAIR_EPOCHS:-20}"
TAG="${ADAIR_TAG:-fourier-order-v1}"

common=(
  --epochs "$EPOCHS"
  --seed 20261130
  --samples-per-epoch 3072
  --sampling-strategy uniform_restoration
  --de-type denoise_25 derain dehaze deblur enhance
  --patch-size 192
  --batch-size 2
  --accumulate-grad-batches 4
  --num-workers 2
  --precision bf16-mixed
  --deterministic warn
  --warmup-epochs 0
  --lr 5e-6
  --cart-backbone-lr 2e-6
  --new-module-lr 5e-5
  --cart-backbone-scope decoder_latent
  --cart-train-scope frequency
  --cart-task-weight 0
  --cart-balance-weight 0
  --validation-fraction .1
  --validation-batch-size 1
  --validation-regression-penalty 0
  --checkpoint-policy compact
  --reference-backbone "$INIT_CKPT"
  --init-backbone "$INIT_CKPT"
)

arms=(control raster zigzag)
if [[ "${FOURIER_ORDER_DRY_RUN:-0}" == "1" ]]; then
  for arm in "${arms[@]}"; do
    printf '%q ' "$PYTHON_BIN" -u train_experiment.py \
      --model-variant "cart_ablation_fourier_order_${arm}" \
      --run-name "${TAG}-${arm}-${EPOCHS}-seed20261130" "${common[@]}"
    printf '\n'
  done
  exit 0
fi

for arm in "${arms[@]}"; do
  "$PYTHON_BIN" -u train_experiment.py \
    --model-variant "cart_ablation_fourier_order_${arm}" \
    --run-name "${TAG}-${arm}-${EPOCHS}-seed20261130" \
    "${common[@]}"
done
