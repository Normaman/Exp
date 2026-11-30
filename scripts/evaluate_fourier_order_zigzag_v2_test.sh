#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${ADAIR_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
CKPT="${1:-experiment_checkpoints/fourier-order-zigzag-v2-20-seed20261130/best-macro-002-0.0241.ckpt}"
DATA_ROOT="${2:-/home/ecust/project/data/test}"
OUT_ROOT="${3:-experiment_results/fourier_order/evaluations}"
CKPT_TAG="$(basename "${CKPT%.*}")"

exec "$PYTHON_BIN" -u -m experiments.fourier_order.evaluate \
  --scan-order native \
  --ckpt "$CKPT" \
  --data-root "$DATA_ROOT" \
  --output-root "$OUT_ROOT" \
  --result-name "zigzag-v2-${CKPT_TAG}-full-test" \
  --tasks enhance denoise derain dehaze deblur \
  --denoise-sigmas 25 \
  --seed 0 \
  --max-images 0 \
  --tile-size 256 \
  --tile-overlap 32 \
  --tile-tasks deblur \
  --tile-batch-size 1 \
  --save-images \
  --resume-evaluation
