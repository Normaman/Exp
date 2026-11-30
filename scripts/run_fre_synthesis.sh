#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -n "${ADAIR_TRAIN_ROOT:-}" ]]; then
  train_root="$ADAIR_TRAIN_ROOT"
elif [[ -d /root/autodl-tmp/data_reduced/Train ]]; then
  train_root=/root/autodl-tmp/data_reduced/Train
else
  train_root=data_reduced/Train
fi
exec "${ADAIR_PYTHON:-python}" -u -m experiments.fre_synthesis.run \
  --train-root "$train_root" "$@"
