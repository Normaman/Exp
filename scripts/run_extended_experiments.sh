#!/usr/bin/env bash
set -euo pipefail

# Formal 40-epoch from-scratch baseline.
python train_experiment.py \
  --model-variant original \
  --run-name profile-original-40-seed20260909 \
  --sampling-strategy original_profile \
  --epochs 40 \
  --warmup-epochs 4 \
  --batch-size 2 \
  --accumulate-grad-batches 4 \
  --checkpoint-every 10

# Formal 40-epoch structural comparison.
python train_experiment.py \
  --model-variant performance_v2 \
  --run-name profile-performance-v2-40-seed20260909 \
  --sampling-strategy original_profile \
  --epochs 40 \
  --warmup-epochs 4 \
  --batch-size 2 \
  --accumulate-grad-batches 4 \
  --checkpoint-every 10

# CRUR-v2 receives 20 staged epochs after the common 40-epoch backbone.
python train_experiment.py \
  --model-variant crur_v2 \
  --init-backbone experiment_checkpoints/profile-original-40-seed20260909/last.ckpt \
  --run-name profile-crur-v2-total60-seed20260909 \
  --sampling-strategy original_profile \
  --epochs 20 \
  --warmup-epochs 2 \
  --batch-size 2 \
  --accumulate-grad-batches 4 \
  --specialist-epochs 3 \
  --router-epochs 3 \
  --checkpoint-every 5

# Equal-exposure control: original backbone also receives 20 fresh-schedule epochs.
python train_experiment.py \
  --model-variant original \
  --init-backbone experiment_checkpoints/profile-original-40-seed20260909/last.ckpt \
  --run-name profile-original-total60-seed20260909 \
  --sampling-strategy original_profile \
  --epochs 20 \
  --warmup-epochs 2 \
  --batch-size 2 \
  --accumulate-grad-batches 4 \
  --checkpoint-every 5
