#!/usr/bin/env bash
# Inference-only. Use a fresh --output directory for every audit.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${CART_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -m experiments.frequency_interaction_audit "$@"
