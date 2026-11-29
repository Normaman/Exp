# Five-task unified frequency supervision

Use `bash scripts/run_frequency_loss_all.sh` for the current objective.
This isolated entrypoint defaults to frequency-loss-all-v1 with scope=all.
The previous rain/noise-targeted experiment remains available as an ablation.

Every restored/clean image pair, regardless of its degradation identity, receives
the same objective and the same scalar coefficient within an arm:

- l1: final-image L1 for all samples.
- fft: L1 + lambda * mean real/imaginary complex FFT L1 for all samples.
- focal: L1 + lambda * focal spectral error for all samples. Focal weights depend
  on each image's current spectral error, not a degradation category.

The network always receives only the degraded image, during both training and
testing. Known task IDs stratify the training sampler, calibration inventory and
metric reports; they do not select a network route or a loss weight. Task-aware
training supervision can still yield blind inference, but this study additionally
uses a uniform loss without a task mask.

Calibration uses four training crops from each of the five families (20 total),
with no model updates. The resulting coefficient is shared across tasks; output
gradient ratios per family are recorded for diagnosis, not used as task weights.
Using equal-family calibration does not guarantee equal gradients during training
or preservation of other tasks' accuracy.

The base loss study implementation and signed rain/noise records are unchanged.
The wrapper signs its own source, the parent implementation and its two scripts.
All entrypoints (queue, training child, evaluation child, resume) use this same
identity and five-family calibration recipe.

```bash
# Preview
bash scripts/run_frequency_loss_all.sh --dry-run
# Calibration only, CPU default; no formal training
bash scripts/run_frequency_loss_all.sh --phase prepare
# One queue: L1 / FFT-L1 / FFL,30 new epochs each
bash scripts/run_frequency_loss_all.sh
# Full test, best and last, PNGs, all611 GoPro frames
bash scripts/evaluate_frequency_loss_all.sh
```

Source remains the tested L2-Star epoch25. All active backbone weights trainable,
constant grouped LRs, patch192, batch2/accumulation4,3072 samples per epoch,
five families equal20%, denoising sigma25. Loss coefficient ramps during epoch1.
Only the spectral arm's objective differs from the equally continued L1 control.
