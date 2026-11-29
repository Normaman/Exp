#!/usr/bin/env bash
# Last completely saved epoch after interruption; same protocol as best.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/evaluate_invariant_encoder_best_last.sh "$@" --which last
