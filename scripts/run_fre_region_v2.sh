#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -n "${ADAIR_TRAIN_ROOT:-}" ]]; then
  task_train_root="$ADAIR_TRAIN_ROOT"
elif [[ -d /root/autodl-tmp/data_reduced/Train ]]; then
  task_train_root=/root/autodl-tmp/data_reduced/Train
else
  task_train_root=data_reduced/Train
fi
# A=global, B=fixed, C=condition; sequential OFFLINE queue. No V1 resume.
# Explicit user command is required to launch; --dry-run performs no writes.
exec "${ADAIR_PYTHON:-python}" -u -m experiments.fre_region_v2.run \
  --train-root "$task_train_root" "$@"
