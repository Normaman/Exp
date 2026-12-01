#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${ADAIR_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
DATA_ROOT="${ADAIR_TEST_ROOT:-/home/ecust/project/data/test}"
OUTPUT_ROOT="${ADAIR_OUTPUT_ROOT:-experiment_results/frequency_relation/evaluations}"
CHECKPOINT_DIR="experiment_checkpoints/frequency-relation-v1-spectral-20-seed20261130"
BEST_CKPT="${CHECKPOINT_DIR}/best-macro-031--0.1398.ckpt"
LAST_CKPT="${CHECKPOINT_DIR}/last.ckpt"
WHICH="${1:-best}" # best | last | both

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "Test data directory not found: $DATA_ROOT" >&2
  exit 1
fi

evaluate_one() {
  local label="$1"
  local ckpt="$2"
  if [[ ! -s "$ckpt" ]]; then
    echo "Checkpoint not found: $ckpt" >&2
    exit 1
  fi

  "$PYTHON_BIN" -u -m experiments.frequency_relation.evaluate \
    --relation-intervention native \
    --ckpt "$ckpt" \
    --data-root "$DATA_ROOT" \
    --output-root "$OUTPUT_ROOT" \
    --result-name "frequency-relation-v1-${label}-full-test" \
    --tasks enhance denoise derain dehaze deblur \
    --denoise-sigmas 25 \
    --seed 0 \
    --max-images 0 \
    --tile-size 256 \
    --tile-overlap 32 \
    --tile-tasks deblur \
    --tile-batch-size 1 \
    --resume-evaluation \
    ${ADAIR_SAVE_IMAGES:+--save-images}
}

case "$WHICH" in
  best) evaluate_one "best-epoch31" "$BEST_CKPT" ;;
  last) evaluate_one "last-epoch40" "$LAST_CKPT" ;;
  both)
    evaluate_one "best-epoch31" "$BEST_CKPT"
    evaluate_one "last-epoch40" "$LAST_CKPT"
    ;;
  *) echo "Usage: $0 [best|last|both]" >&2; exit 2 ;;
esac
