#!/usr/bin/env bash
# Default: new-phase best and last, full five-task standard tests, saved PNGs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/resume_bottleneck_afem_high_lr.sh --phase evaluate "$@"
