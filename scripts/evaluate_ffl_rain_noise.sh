#!/usr/bin/env bash
# FFL epoch10 best: full Rain100L100 + BSD68 sigma25, FP32, with PNG output.
# No training. Resume verified per-image metrics if evaluation is interrupted.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
ffl_python="${STRUCTURE_PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
"${ffl_python}" -c 'from experiments.official_msfn.run import ensure_gpu_idle; ensure_gpu_idle()'
exec "${ffl_python}" -u -m experiments.loss_comparison \
  --ckpt experiment_checkpoints/loss-comparison-10ep-v1-focal-10-seed20261013/best-balanced-009-0.2645.ckpt \
  --data-root /home/ecust/project/data/test \
  --output-root experiment_results/frequency_loss/loss-comparison-10ep-v1/evaluations \
  --result-name focal-best-epoch010-rain-noise-test \
  --tasks denoise derain --denoise-sigmas 25 \
  --seed 0 --max-images 0 --save-images --resume-evaluation \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1 \
  "$@"
