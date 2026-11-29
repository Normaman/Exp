#!/usr/bin/env bash
# Same tag and dual arm as run_dual_spatial_frequency.sh; select the validation best.
# Full five-task testing, sigma25 denoising, PNG output, full GoPro by default.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/evaluate_spatial_frequency.sh --tag dual-fre123-s25-v1 "$@" --arms dual --phase evaluate
