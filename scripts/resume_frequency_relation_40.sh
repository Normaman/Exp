#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN_NAME="frequency-relation-v1-spectral-20-seed20261130"
CHECKPOINT="experiment_checkpoints/${RUN_NAME}/last.ckpt"
PYTHON_BIN="/home/ecust/miniconda3/envs/dl/bin/python"

# Never launch a second copy over the same run/checkpoint directory.
if pgrep -af '[t]rain_experiment.py.*frequency-relation-v1-spectral-20-seed20261130' >/dev/null; then
  echo "A frequency-relation spectral training process is already running. Wait for it to finish before resuming to 40 epochs." >&2
  exit 2
fi

if [[ ! -s "$CHECKPOINT" ]]; then
  echo "Missing resume checkpoint: $CHECKPOINT" >&2
  exit 1
fi

exec "$PYTHON_BIN" -u train_experiment.py \
  --model-variant cart_ablation_frequency_relation_spectral \
  --run-name "$RUN_NAME" \
  --epochs 40 \
  --seed 20261130 \
  --samples-per-epoch 3072 \
  --sampling-strategy uniform_restoration \
  --de-type denoise_25 derain dehaze deblur enhance \
  --patch-size 192 \
  --batch-size 2 \
  --accumulate-grad-batches 4 \
  --num-workers 2 \
  --precision bf16-mixed \
  --deterministic warn \
  --warmup-epochs 0 \
  --warmup-start-lr 0 \
  --lr 5e-6 \
  --cart-backbone-lr 2e-6 \
  --new-module-lr 5e-5 \
  --cart-backbone-scope decoder_latent \
  --cart-train-scope frequency \
  --cart-task-weight 0 \
  --cart-balance-weight 0 \
  --validation-fraction .1 \
  --validation-batch-size 1 \
  --validation-regression-penalty 0 \
  --checkpoint-policy compact \
  --reference-backbone ckpt/adair5d.ckpt \
  --resume "$CHECKPOINT"
