#!/usr/bin/env bash
# Skip the already explored AdaIR continuation control. A separate tag keeps
# the existing four-arm manifest/checkpoints valid and leaves its source intact.
# Only launch after the old queue has exited; the shared runner checks overlap.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_context_spatial_study.sh \
  --tag context-spatial-v1-bcd \
  --arms scale local context \
  "$@"
