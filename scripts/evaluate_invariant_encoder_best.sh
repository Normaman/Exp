#!/usr/bin/env bash
# Validation-selected best: five full test tasks, sigma25, FP32, save PNG.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/evaluate_invariant_encoder_best_last.sh "$@" --which best
