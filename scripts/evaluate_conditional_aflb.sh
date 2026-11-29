#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${ADAIR_PYTHON:-python}" -u -m experiments.conditional_aflb.evaluate "$@"
