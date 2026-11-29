#!/usr/bin/env bash
# Three-scale spatial/frequency dual streams with reciprocal cross-attention.
# Source: trained soft-band + TKSA best-balanced; sigma25-only five tasks.
# Targets: fre1/fre2/fre3, six spatial cross-attention operators in total.
# Default: 40 epochs, batch2/accumulate4, patch192, constant groupwise LRs.
# New run directory; never resumes the decoder20-TKSA experiment.
# Extra arguments such as --dry-run, --preflight-only, --epochs and --tag
# are forwarded; this entry point always selects the dual training arm.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_spatial_frequency.sh --tag dual-fre123-s25-v1 "$@" --arms dual --phase train
