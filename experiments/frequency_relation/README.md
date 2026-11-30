# Frequency-conditioned restoration relations (single-scale pilot)

This pilot changes the **object of interaction** at `fre3`. The original
`L/H -> FreRefine -> channel-cross-attention` path is not executed there.
Instead, local spatial attention is computed over the current restoration
feature `S`: its Q/K/V and therefore its values all come from `S`. Four
complementary radial Fourier components of the degraded RGB input produce
band-specific Q/K relations; a per-window gate combines those relations into
an additive bias on the restoration attention logits. Thus the spectrum
changes *where restoration features attend*, not the values being restored.

At `fre1` and `fre2`, the fixed-soft-band carrier and original Fre interaction
remain unchanged. This is a one-scale mechanism test, not a claimed full-network
replacement. `fre3.para1/para2` preserve the original residual interface;
the copied `para1` starts at zero, so the module initially outputs `S` and can
learn its response without an abrupt initialization jump. Other old `fre3`
parameters remain frozen in the checkpoint only for strict migration and are
not used in forward computation.

## Arms

| arm | What conditions the same relation operator? | Purpose |
|---|---|---|
| `control` | Original fixed-soft-band Fre at all scales | Shared AdaIR carrier |
| `spatial` | Four fixed spatial smoothing scales of the degraded RGB image | Capacity/operator control without Fourier annuli |
| `spectral` | Four complementary radial Fourier bands of the degraded RGB image | Tests spectral conditioning of attention relations |

`spatial` and `spectral` have the same learnable operator, initialization,
parameter count, and restoration Q/K/V; only the conditioning maps differ.
The spectral bands form a partition of unity, so their sum reconstructs the
resized input. This does **not** imply that a band identifies rain versus
texture. The module is inspired by LDT's use of frequency representations to
modulate restoration relations, while the local attention operator is an
AdaIR adaptation, not an LDT reproduction.

## Training (explicitly launch; not started by code edits)

The current zigzag job must finish before using the GPU. The script defaults
to official AdaIR initialization, 20 epochs, five equally sampled task
families (`denoise_25`, derain, dehaze, deblur, enhance), patch 192, batch 2,
accumulation 4, BF16, constant learning rates. It trains `control`, `spatial`,
and `spectral` independently under the same protocol.

```bash
ADAIR_DRY_RUN=1 bash scripts/run_frequency_relation.sh
bash scripts/run_frequency_relation.sh
```

Override arms/tag/epochs with `ADAIR_ARMS="spatial spectral"`, `ADAIR_TAG`,
and `ADAIR_EPOCHS`. No training starts during editing or testing.

## Diagnostics

Evaluate a trained spectral arm with its native condition, then disable or
shuffle frequency maps while keeping restoration features fixed:

```bash
python -m experiments.frequency_relation.evaluate \
  --relation-intervention native --ckpt /path/to/spectral.ckpt
python -m experiments.frequency_relation.evaluate \
  --relation-intervention no_frequency --ckpt /path/to/spectral.ckpt
python -m experiments.frequency_relation.evaluate \
  --relation-intervention shuffle_frequency --ckpt /path/to/spectral.ckpt
```

The first evidence gate is spectral > spatial under equal training, plus a
meaningful output/metric change under `no_frequency` or `shuffle_frequency`.
Then inspect Rain100L and the fixed diagonal-background ROI (including image
24) alongside BSD68 sigma-25 and all other tasks. If the spectral arm does not
beat the spatial control, or interventions barely affect output, do not claim
frequency-conditioned relation learning helped. Validation selects weights;
test data and image 24 are reserved for final reporting/visualization.
