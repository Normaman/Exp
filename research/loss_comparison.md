# Four-arm matched loss comparison (15 new epochs each)

Run offline: `bash scripts/run_loss_comparison.sh`. The queue runs l1, fft,
focal, structure sequentially,15 NEW epochs each (60 total). It does not launch
formal training when scripts are merely prepared or tested. Preview with
`--dry-run`; CPU training-only coefficient calibration with `--phase prepare`.

All arms start independently from the same native Soft+TKSA+L2-Star epoch25
checkpoint, not one another and not the illustrative Fre-attenuated outputs.
The architecture, source weights, fresh AdamW, data order, augmentations,
3072 draws/1536 microbatches/384 updates per epoch, five-family equal sampling,
sigma25-only denoising, patch192/batch2/accumulation4/BF16 are identical. All
active backbone weights are trainable. LR remains constant: main2e-6,
sharedfrequency5e-6, designatedadapter5e-5. No automatic LR decay/early stop.
Each arm gets5760 optimizer updates. This is a matched short-run comparison,
not a claim that15 epochs is sufficient for convergence.

Objectives, uniformly applied to all five tasks:

- l1: mean RGB reconstruction L1 only.
- fft: L1 + lambda*mean complex FFT real/imaginary L1, norm=ortho.
- focal: L1 + lambda*Focal Frequency Loss, detached error-dependent weights.
- structure: L1 + lambda*multiscale signed RGB gradient L1. Average-pool each
  image at scales1/2/4, take horizontal/vertical first differences, compare
  signed differences to GT using L1, average directions and scales equally.
  Equivalent implementation takes gradients of the pooled prediction error.

Structure is a simple supervision control, not a new mechanism or an explicit
semantic preservation mask. It can penalize residual degradation AND damaged
texture; it does not promise to distinguish them. No edge-magnitude-only loss,
task mask, reliability weighting, teacher, pretrained perceptual network, or
test-image-derived target is added. The spatial derivative's DC nullspace is
covered by the common pixel L1. Images stay unclamped for training losses;
all auxiliary math is FP32 under mixed precision.

All three auxiliary coefficients use the SAME20 training crops (four per
family), calibrated once to10% median RGB-output gradient norm relative to L1,
cap10. Each coefficient is one fixed scalar shared across tasks. Calibration
does not update the model or use validation/test data, including image24/74.
Matching RGB-output gradients is not equal parameter-gradient influence and
does not ensure equal training difficulty. Auxiliary coefficients ramp over
the first384 updates (one epoch); LRs do not ramp/decay.

Validation: common370 fixed192 crops each epoch and208 full training-side
holdout images at initialization and every5 epochs. Only the full-image
five-task equal-mean PSNR score selects the single best checkpoint (candidate
epochs5/10/15); last is saved separately. Region diagnostics log background
damage/texture error and affected/flat errors. Standard test image24 is an
illustration only, never used for calibration, training, or checkpoint choice.

Test all arms, best and last, saving PNGs, full611 GoPro:
`bash scripts/evaluate_loss_comparison.sh`.

Outputs: `experiment_results/frequency_loss/loss-comparison-v1/` and
`experiment_checkpoints/loss-comparison-v1-{l1,fft,focal,structure}-15-seed20261013/`.
Existing30-epoch frequency study configurations/weights/results are preserved.
Repeat the same command to resume supported completed-epoch native checkpoints;
configuration/source mismatches fail safely. Different budgets need a new tag.
Use `--arms structure` to run just one arm, not to change the common protocol.
