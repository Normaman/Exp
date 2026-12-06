#!/usr/bin/env bash
# Run only AFTER stopping the existing trainer at a completed epoch checkpoint.
# Same total 50 epochs, optimizer state, batch4/accumulate2 and constant LRs.
# Default lean keeps all restore computations unchanged; grouped is opt-in.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_afr_fre_server.sh --resume --runtime lean "$@"
