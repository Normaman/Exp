#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
task_python="${PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
exec "$task_python" -u -m experiments.starir_conditional_filter.evaluate_suite "$@"
