# Frequency loss continuation study

This package changes supervision only. All three arms initialize from the same
tested L2-Star epoch25 checkpoint. Three soft FreModules, the single TKSA and
two encoder StarBlocks are unchanged. Existing signed experiment files and
weights are not edited.

## References and adaptation

- MIMO-UNet, ICCV2021, official loss code:
  https://github.com/chosj95/MIMO-UNet/blob/main/train.py
- FocalNet, ICCV2023, dual-domain L1, equations6–8:
  https://openaccess.thecvf.com/content/ICCV2023/papers/Cui_Focal_Network_for_Image_Restoration_ICCV_2023_paper.pdf
- Focal Frequency Loss, ICCV2021, official implementation:
  https://github.com/EndlessSora/focal-frequency-loss
  https://arxiv.org/abs/2012.12821

These are established loss mechanisms, not a new architecture or a claim of a
new loss. Their published outcomes do not establish gains for this transfer.

Let E=FFT(prediction-target), with full complex orthonormal FFT and no output
clamping. The fft arm adds mean(|Re(E)|+|Im(E)|)/2, retaining phase information.
This adopts MIMO-UNet's real/imaginary L1 convention but uses ortho normalization
and one final image instead of its unnormalized multiscale outputs. The focal
arm adds mean(stop_gradient(w)*|E|²), where w=|E|/max_HW(|E|), independently per
sample and RGB channel. Alpha1, patch_factor1, no minibatch spectrum averaging,
no logarithm, and no across-batch normalization match the default FFL mechanism.
The zero-error case has finite zero gradients. DC is retained; this is not an
amplitude-only or fixed high-frequency amplification loss. Plain unweighted
spectral L2 is omitted because Parseval makes it equivalent to spatial MSE.

## Matched arms

| arm | objective |
| --- | --- |
| l1 | final image L1, all tasks |
| fft | L1 + calibrated complex FFT real/imaginary L1 |
| focal | L1 + calibrated focal frequency error |

By default the extra spectral term applies only to rain and noise25 samples.
It is summed over selected samples and divided by the **whole batch size**;
other tasks keep their normal L1 term. This is a task-targeted adaptation,
not the original FFL training recipe. Shared network weights can still change
other tasks, so monitor all five. An optional --frequency-scope all requires a
separate tag and is a separate ablation, not the default.

Calibration uses the first four training sampler draws per rain/noise family
at the common continuation data epoch, with the same patch192 augmentation as
training. It runs the source model in FP32, then computes losses and gradients
only at detached restored RGB outputs. It performs **no model backward/update**.
For each spectral arm, one fixed scalar is chosen to target10% of L1's median
output-gradient norm, capped at10. The actual achieved ratio is saved. This is
an engineering calibration, not a method from the cited papers or a guarantee
of parameter-gradient balance. Once written, calibration is checksummed and
shared across all arms. No validation or test ground truth sets the weight.
The spectral coefficient ramps from zero over the first384 optimizer updates;
learning rates themselves remain constant. Logs record pixel, spectral and
weighted spectral losses separately, and every200 microbatches the added loss's
output-gradient norm ratio and cosine vs L1. This does not measure shared
parameter-gradient conflicts between tasks.

## Offline commands

```bash
# Preview all three runs; no writes, calibration or training
bash scripts/run_frequency_loss.sh --dry-run

# Training-only output-gradient calibration; CPU default, no training
bash scripts/run_frequency_loss.sh --phase prepare

# One command: calibrate if needed, then train l1/fft/focal sequentially
bash scripts/run_frequency_loss.sh

# Optionally train only a selected arm; same previously recorded recipe
bash scripts/run_frequency_loss.sh --arms fft

# Test both validation-selected best and last for every arm; PNGs saved
bash scripts/evaluate_frequency_loss.sh
# Single arm/checkpoint:
bash scripts/evaluate_frequency_loss.sh --arms focal --which best

# Report already completed validation results
bash scripts/run_frequency_loss.sh --phase report
```

The default is30 **new epochs per arm**, not30 epochs including source training.
This is a queue of three runs,90 new epochs total. Each uses3072 sampled images,
1536 microbatches, batch2/accumulation4,384 optimizer updates, patch192, BF16,
five task families equal20%, denoising onlysigma25. New-module LR5e-5, frequency
LR5e-6, backbone LR2e-6, constant. All active backbone parameters trainable.
All arms start fresh AdamW equally; later native resume restores that arm's
moments, scheduler and deterministic sampler epoch. Source data epoch continues
from40+25=65. There is no new module fitting or teacher loss.

Every epoch records the fixed370 crop-validation conditions and background /
rain-affected / noise-texture diagnostics. Every5 epochs the same208 heldout
full images select best by equal five-task mean PSNR improvement vs official.
Only one best and last are kept. Initial and periodic full validation print
sample progress; references are cached once for the shared study. Validation
uses FP32 and the same RGB/skimage metrics as testing. No automatic early stop
or LR reduction. Standard testing uses all LOL15, BSD68sigma25, Rain100L100,
SOTS500 and GoPro611, tiles256/32 only for GoPro, with incremental metrics / PNGs.

Results: experiment_results/frequency_loss/frequency-loss-v1/.
Weights: experiment_checkpoints/frequency-loss-v1-{arm}-30-seed20261013/.

Judge the spectral arms against the new L1 continuation, not only against the
epoch25 source. Report all five tasks and simultaneous background protection /
degradation removal. A lower frequency loss is insufficient evidence of better
restoration. The historical 0.004dB noise improvement is small; repeat seeds or
paired uncertainty estimates are needed for a strong reproducibility claim.
