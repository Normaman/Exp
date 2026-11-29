#!/usr/bin/env bash
# ONLY bottleneck RFEM+AFEM: completed epoch16 ->36, twenty ADDITIONAL epochs.
# Independent tag; neither overwrites nor starts the earlier plus10 branch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/resume_bottleneck_afem_high_lr.sh \
  --tag bottleneck-afem-high-lr-20ep-v1 --additional-epochs 20 "$@"
