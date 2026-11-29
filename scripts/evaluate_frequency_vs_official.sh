#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
exec "${PYTHON_BIN}" -u -m experiments.frequency_validation_suite.evaluate_selected "$@"
