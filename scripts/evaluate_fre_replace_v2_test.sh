#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
if [[ -n "${ADAIR_PYTHON:-}" ]]; then
  PYTHON_BIN="$ADAIR_PYTHON"
elif [[ -x /root/miniconda3/bin/python ]]; then
  PYTHON_BIN=/root/miniconda3/bin/python
elif [[ -x /home/ecust/miniconda3/envs/dl/bin/python ]]; then
  PYTHON_BIN=/home/ecust/miniconda3/envs/dl/bin/python
else
  PYTHON_BIN=python
fi
if [[ -n "${ADAIR_TEST_ROOT:-}" ]]; then
  DATA_ROOT="$ADAIR_TEST_ROOT"
elif [[ -d /root/autodl-tmp/test ]]; then
  DATA_ROOT=/root/autodl-tmp/test
else
  DATA_ROOT=/home/ecust/project/data/test
fi
OUTPUT_ROOT="${ADAIR_OUTPUT_ROOT:-experiment_results/fre_replace_v2/evaluations}"
CKPT="${1:?Usage: $0 checkpoint.ckpt [native|no_prompt|shuffle_prompt]}"
PROMPT="${2:-native}"
LABEL="$(basename "$(dirname "$CKPT")")-$(basename "$CKPT" .ckpt)-${PROMPT}"

[[ -d "$DATA_ROOT" ]] || { echo "Test data directory not found: $DATA_ROOT" >&2; exit 1; }
[[ -s "$CKPT" ]] || { echo "Checkpoint not found: $CKPT" >&2; exit 1; }

"$PYTHON_BIN" -u -m experiments.local_band_transfer_v2.evaluate \
  --band-prompt "$PROMPT" --ckpt "$CKPT" \
  --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
  --result-name "$LABEL" --tasks enhance denoise derain dehaze deblur \
  --denoise-sigmas 25 --seed 0 --max-images 0 \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur \
  --tile-batch-size 1 --resume-evaluation
