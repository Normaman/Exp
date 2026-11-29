#!/usr/bin/env bash
# Evaluate ONLY the trained RFEM+AFEM insertion arm, not the untrained AFEM arm.
# Default: best + last; full five-task tests, sigma25, full GoPro, saved PNGs.
# This delegates to the existing signed evaluator without changing study code.
#
# bash scripts/evaluate_bottleneck_afem_current.sh
# bash scripts/evaluate_bottleneck_afem_current.sh --which best
# bash scripts/evaluate_bottleneck_afem_current.sh --which last
# bash scripts/evaluate_bottleneck_afem_current.sh --dry-run
# Repeating a command resumes compatible saved evaluation results.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/evaluate_bottleneck_afem.sh --arms rfem_afem "$@"
