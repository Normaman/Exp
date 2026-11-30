# Fourier-order interaction pilot

This is an AdaIR-specific **hypothesis test inspired by FourierMamba (ICML
2025)**, not a reproduction of its selective state-space model. The environment
does not include `mamba_ssm`; this pilot uses a bidirectional PyTorch GRU to
test the narrower question: does processing the same complex Fourier
coefficients in low-to-high zigzag order help more than processing them in
raster order?

The three arms share a fixed, non-empty soft-band carrier and official AdaIR
initialization:

| Arm | FreRefine behavior |
| --- | --- |
| `control` | Existing pretrained FreRefine; no sequence mixer |
| `raster` | Same FreRefine plus a zero-initialized spectral sequence correction in raster order |
| `zigzag` | Same correction, with Fourier bins ordered low-to-high by radius and alternating angle |

The correction is integrated into `FreRefine` at all three scales. Its scalar
gain starts at zero, so all arms produce exactly the same output before
training. This keeps the pretrained function intact while the new relation
learner warms up. It does **not** yet claim that the old gate path can be
removed; a successful result is the evidence needed before attempting that
higher-risk replacement.

## Train

```bash
bash scripts/run_fourier_order.sh
```

Defaults: 20 epochs, 3,072 draws/epoch, 192-pixel patches, batch 2 with 4-step
gradient accumulation, five equally sampled restoration families with only
`denoise_25`, bf16, and constant peak learning rates. `control`, `raster`, and
`zigzag` use separate runs and the same seed/data protocol. This script starts
training only when explicitly run; the current code changes do not launch a
training job.

Set `FOURIER_ORDER_DRY_RUN=1` to print commands without training. To change the
source checkpoint, set `ADAIR_INIT_CKPT=/path/to/checkpoint`.

## Evaluate and interpret

```bash
bash scripts/evaluate_fourier_order.sh \
  --ckpt experiment_checkpoints/fourier-order-v1-zigzag-20-seed20261130/best-balanced-XXX.ckpt \
  --data-root /path/to/test --output-root experiment_results/fourier_order/evaluations \
  --result-name zigzag-test --tasks enhance denoise derain dehaze deblur \
  --seed 0 --max-images 0 --save-images --resume-evaluation
```

After training, compare `raster` with `zigzag` at equal capacity and budget.
Then evaluate the trained zigzag checkpoint once natively and once with
`--scan-order shuffle`. If zigzag does not beat raster, or shuffling the
trained ordering does not materially alter the output/metrics, the proposed
frequency-order relation has not been supported. Rain100L gains must be read
alongside the fixed diagonal-background ROI diagnostics and denoising/dehazing
metrics; a PSNR gain alone does not prove grid preservation.
