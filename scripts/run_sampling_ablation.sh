#!/usr/bin/env bash
set -euo pipefail

# Sampling-only ablation: architecture, seed, optimizer, schedule, effective
# batch size, samples per epoch, and reduced dataset are identical.

python train_experiment.py \
  --model-variant original \
  --run-name sampling-profile-original-40-seed20260909 \
  --sampling-strategy original_profile \
  --epochs 40 \
  --warmup-epochs 4 \
  --batch-size 2 \
  --accumulate-grad-batches 4 \
  --samples-per-epoch 1024 \
  --checkpoint-every 20

python train_experiment.py \
  --model-variant original \
  --run-name sampling-uniform-original-40-seed20260909 \
  --sampling-strategy uniform_restoration \
  --epochs 40 \
  --warmup-epochs 4 \
  --batch-size 2 \
  --accumulate-grad-batches 4 \
  --samples-per-epoch 1024 \
  --checkpoint-every 20
