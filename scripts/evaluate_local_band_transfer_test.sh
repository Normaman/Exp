#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${ADAIR_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
DATA_ROOT="${ADAIR_TEST_ROOT:-/home/ecust/project/data/test}"
OUTPUT_ROOT="${ADAIR_OUTPUT_ROOT:-experiment_results/local_band_transfer/evaluations}"
CKPT="${1:?Usage: $0 checkpoint.ckpt [native|no_prompt|shuffle_prompt]}"
PROMPT="${2:-native}"
LABEL="$(basename "$(dirname "$CKPT")")-$(basename "$CKPT" .ckpt)-${PROMPT}"

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "Test data directory not found: $DATA_ROOT" >&2
  exit 1
fi
if [[ ! -s "$CKPT" ]]; then
  echo "Checkpoint not found: $CKPT" >&2
  exit 1
fi

"$PYTHON_BIN" -u -m experiments.local_band_transfer.evaluate \
  --band-prompt "$PROMPT" --ckpt "$CKPT" \
  --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
  --result-name "$LABEL" --tasks enhance denoise derain dehaze deblur \
  --denoise-sigmas 25 --seed 0 --max-images 0 \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur \
  --tile-batch-size 1 --resume-evaluation
