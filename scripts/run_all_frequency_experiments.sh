#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${CART_PYTHON:-python}" -m scripts.run_frequency_validation_suite "$@"
