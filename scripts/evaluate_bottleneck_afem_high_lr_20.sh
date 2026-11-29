#!/usr/bin/env bash
# Matching plus20 study: default best + last, full tests, saved PNGs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/resume_bottleneck_afem_high_lr_20.sh --phase evaluate "$@"
