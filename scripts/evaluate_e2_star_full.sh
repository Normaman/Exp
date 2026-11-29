#!/usr/bin/env bash
# Evaluate only the E2 full-Star arm. Defaults: best checkpoint, saved PNGs,
# sigma25 denoising, all test images including full GoPro. No training/fitting.
# --which last       : last completely saved epoch
# --which best last  : both checkpoints, sequentially
# --dry-run          : preview only, no GPU inference or result writes
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$PROJECT_ROOT/scripts/evaluate_e2_star_expansion.sh" \
  --arms full --which best "$@"
