#!/usr/bin/env bash
set -euo pipefail

mode="${1:-aware}"
backbone="experiment_checkpoints/sampling-profile-original-40-seed20260909/last.ckpt"

run_control() {
  python train_experiment.py \
    --model-variant original \
    --init-backbone "${backbone}" \
    --run-name rain-control-original-total70-seed20260909 \
    --sampling-strategy original_profile \
    --epochs 30 \
    --warmup-epochs 2 \
    --lr 1e-4 \
    --samples-per-epoch 2048 \
    --batch-size 2 \
    --accumulate-grad-batches 4 \
    --checkpoint-every 5
}

run_aware() {
  python train_experiment.py \
    --model-variant original \
    --init-backbone "${backbone}" \
    --run-name rain-aware-original-total70-seed20260909 \
    --sampling-strategy rain_focused \
    --rain-crop-candidates 4 \
    --rain-region-loss-weight 0.5 \
    --rain-gradient-loss-weight 0.1 \
    --rain-mask-dilation 3 \
    --epochs 30 \
    --warmup-epochs 2 \
    --lr 1e-4 \
    --samples-per-epoch 2048 \
    --batch-size 2 \
    --accumulate-grad-batches 4 \
    --checkpoint-every 5
}

case "${mode}" in
  control)
    run_control
    ;;
  aware)
    run_aware
    ;;
  all)
    run_control
    run_aware
    ;;
  *)
    echo "Usage: bash scripts/run_rain_recovery_ablation.sh [aware|control|all]" >&2
    exit 2
    ;;
esac
