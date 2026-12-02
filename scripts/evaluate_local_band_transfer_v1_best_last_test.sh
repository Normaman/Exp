#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CKPT_DIR="${1:-experiment_checkpoints/local-band-transfer-v1-proposal-20-seed20261201}"
PROMPT="${2:-native}"
SINGLE_EVAL="scripts/evaluate_local_band_transfer_test.sh"

if [[ ! -d "$CKPT_DIR" ]]; then
  echo "Checkpoint directory not found: $CKPT_DIR" >&2
  exit 1
fi

mapfile -t BEST_CKPTS < <(find "$CKPT_DIR" -maxdepth 1 -type f -name 'best-macro-*.ckpt' -print | sort)
if [[ ${#BEST_CKPTS[@]} -ne 1 ]]; then
  echo "Expected exactly one best-macro checkpoint in $CKPT_DIR; found ${#BEST_CKPTS[@]}" >&2
  exit 1
fi

LAST_CKPT="$CKPT_DIR/last.ckpt"
if [[ ! -s "$LAST_CKPT" ]]; then
  echo "Missing or empty last checkpoint: $LAST_CKPT" >&2
  exit 1
fi

echo "Evaluating best: ${BEST_CKPTS[0]}"
bash "$SINGLE_EVAL" "${BEST_CKPTS[0]}" "$PROMPT"

echo "Evaluating last: $LAST_CKPT"
bash "$SINGLE_EVAL" "$LAST_CKPT" "$PROMPT"

echo "Both evaluations finished. Results are under ${ADAIR_OUTPUT_ROOT:-experiment_results/local_band_transfer/evaluations}."
