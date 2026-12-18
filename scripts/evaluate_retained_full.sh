#!/usr/bin/env bash
set -euo pipefail
cd /root/Exp/retained-full-1217
exec bash scripts/evaluate_retained_full.sh "$@"
