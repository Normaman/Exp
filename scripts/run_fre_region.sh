#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Offline entry only. Default: one NEW arm, not another original baseline run.
# Defaults: reduced Train, sigma25, 3072 draws = 1536 batches = 384 updates,
# official transfer, fully unfrozen active backbone, 20 epochs, constant LRs.
exec "${ADAIR_PYTHON:-python}" -u -m experiments.fre_region.run "$@"
