#!/usr/bin/env bash
# Continue SINGLE-scale function fitting from the existing 3 epochs, at most 12 total.
# This launcher does not run reconstruction training or the multi-scale arm.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${CART_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}" -m experiments.msfn_transfer_single "$@"
