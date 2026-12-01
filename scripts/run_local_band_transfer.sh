#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

PYTHON_BIN="${ADAIR_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
INIT_CKPT="${ADAIR_INIT_CKPT:-ckpt/adair5d.ckpt}"
TAG="${ADAIR_TAG:-local-band-transfer-v1}"
EPOCHS="${ADAIR_EPOCHS:-20}"
SEED="${ADAIR_SEED:-20261201}"
read -r -a ARMS <<< "${ADAIR_ARMS:-proposal}"

for arm in "${ARMS[@]}"; do
  run_name="${TAG}-${arm}-${EPOCHS}-seed${SEED}"
  command=("$PYTHON_BIN" -u train_experiment.py
    --model-variant "cart_ablation_local_band_transfer_${arm}"
    --run-name "$run_name" --epochs "$EPOCHS" --seed "$SEED"
    --samples-per-epoch 3072 --sampling-strategy uniform_restoration
    --de-type denoise_25 derain dehaze deblur enhance --patch-size 192
    --batch-size 2 --accumulate-grad-batches 4 --num-workers 2
    --precision bf16-mixed --deterministic warn --warmup-epochs 0
    --warmup-start-lr 0 --lr 5e-6 --cart-backbone-lr 2e-6
    --new-module-lr 5e-5 --cart-backbone-scope decoder_latent
    --cart-train-scope frequency --cart-task-weight 0 --cart-balance-weight 0
    --validation-fraction .1 --validation-batch-size 1
    --validation-regression-penalty 0 --checkpoint-policy compact
    --reference-backbone "$INIT_CKPT" --init-backbone "$INIT_CKPT")
  printf 'Running:'; printf ' %q' "${command[@]}"; printf '\n'
  if [[ "${ADAIR_DRY_RUN:-0}" != "1" ]]; then
    "${command[@]}"
  fi
done
