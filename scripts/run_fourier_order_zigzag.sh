#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

PYTHON_BIN="${ADAIR_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
INIT_CKPT="${ADAIR_INIT_CKPT:-ckpt/adair5d.ckpt}"
EPOCHS="${ADAIR_EPOCHS:-20}"
# v2 avoids resuming the earlier zero-LR run/checkpoint.
TAG="${ADAIR_TAG:-fourier-order-zigzag-v2}"
RUN_NAME="${TAG}-${EPOCHS}-seed20261130"
LAST_CKPT="experiment_checkpoints/${RUN_NAME}/last.ckpt"

command=(
  "$PYTHON_BIN" -u train_experiment.py
  --model-variant cart_ablation_fourier_order_zigzag \
  --run-name "$RUN_NAME" \
  --epochs "$EPOCHS" \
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
  --reference-backbone "$INIT_CKPT"
)

if [[ -s "$LAST_CKPT" ]]; then
  # Refuse to resume an old/broken checkpoint that still has zero learning rates.
  "$PYTHON_BIN" - "$LAST_CKPT" "$EPOCHS" <<'PY'
import sys
import torch

path, requested_epochs = sys.argv[1], int(sys.argv[2])
checkpoint = torch.load(path, map_location="cpu", weights_only=False)
if checkpoint.get("hyper_parameters", {}).get("model_variant") != "cart_ablation_fourier_order_zigzag":
    raise SystemExit(f"Refusing to resume checkpoint from another model: {path}")
if int(checkpoint.get("hyper_parameters", {}).get("max_epochs", -1)) != requested_epochs:
    raise SystemExit(f"Checkpoint epoch budget differs from ADAIR_EPOCHS={requested_epochs}: {path}")
if int(checkpoint.get("epoch", -1)) + 1 >= requested_epochs:
    raise SystemExit(f"Checkpoint is already complete; not resuming: {path}")
groups = checkpoint.get("optimizer_states", [{}])[0].get("param_groups", [])
if not groups or any(float(group.get("lr", 0.0)) <= 0.0 for group in groups):
    raise SystemExit(f"Refusing to resume checkpoint with zero/invalid learning rate: {path}")
print(f"Validated resume checkpoint: epoch {checkpoint['epoch'] + 1}/{requested_epochs}")
PY
  command+=(--resume "$LAST_CKPT")
else
  echo "No last.ckpt found; starting from official AdaIR weights (not resuming)." >&2
  command+=(--init-backbone "$INIT_CKPT")
fi

exec "${command[@]}"
