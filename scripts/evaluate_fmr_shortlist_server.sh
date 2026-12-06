#!/usr/bin/env bash
# Inference only: three validation-selected checkpoints, identical full public tasks.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
task_python="${ADAIR_PYTHON:-/root/miniconda3/bin/python}"
"$task_python" -c 'from experiments.local_band_transfer_v2.run import check_gpu_idle; check_gpu_idle()'
common=(--data-root /root/autodl-tmp/test
  --output-root experiment_results/fmr_shortlist/public-rain-noise-low-20261205
  --tasks enhance denoise derain --denoise-sigmas 25 --seed 0
  --max-images 0 --save-images --resume-evaluation)
"$task_python" -u infra/evaluate_afem_export.py \
  --ckpt ckpt/cross-band-kernel-source-afem-best26.pt \
  --result-name afem-source-best26 "${common[@]}"
"$task_python" -u -m experiments.fmr_fre.evaluate \
  --ckpt experiment_checkpoints/fmr-fre-4090-v1-full/best-macro-015--0.0248.ckpt \
  --result-name fmr-v1-best16 "${common[@]}"
"$task_python" -u -m experiments.fmr_fre_v2.evaluate \
  --ckpt experiment_checkpoints/fmr-fre-v2-4090-b32-v1-mutual/best-macro-015--0.0587.ckpt \
  --result-name fmr-v2-best16 "${common[@]}"
