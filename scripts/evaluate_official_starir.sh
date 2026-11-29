#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
task_python="${PYTHON:-/home/ecust/miniconda3/envs/dl/bin/python}"
exec "$task_python" -u -m experiments.evaluate_official_starir \
  --ckpt ckpt/StarIR-AIO-5D.ckpt \
  --data-root /home/ecust/project/data/test \
  --output-root experiment_results/starir_official \
  --result-name official-5d-sigma25-full-v1 \
  --tasks enhance denoise derain dehaze deblur \
  --denoise-sigmas 25 --seed 0 --max-images 0 \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur \
  --save-images --resume-evaluation "$@"
