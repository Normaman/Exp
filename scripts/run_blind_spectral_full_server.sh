#!/usr/bin/env bash
# Evaluate the immutable release independently of the training tree.
set -euo pipefail
cd /root/Exp/releases/blind-spectral-v1
dest=experiment_results/spectral_support/full-v1
mkdir -p "$dest"
exec 9>"$dest/launch.lock"
if ! flock -n 9; then echo 'Evaluation is running.'; exit 0; fi
if [[ ! -c /dev/nvidiactl || ! -x /usr/bin/nvidia-smi ]]; then
    echo 'No CUDA device in this container.' >&2
    exit 75
fi
if [[ -e "$dest/progress.json" ]] && grep -q '"complete": true' "$dest/progress.json"; then
    echo 'Evaluation is complete.'
    cat "$dest/summary.csv"
    exit 0
fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
    echo 'GPU is occupied. No other work was stopped.' >&2
    exit 75
fi
sha256sum --quiet -c release.sha256
nohup bash scripts/evaluate_blind_spectral_full.sh --images >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$dest/pid"
echo "PID $pid; tail -f $PWD/$dest/run.log"
