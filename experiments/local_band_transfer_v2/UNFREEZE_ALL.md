# Full AdaIR backbone continuation of the CURRENT fixed-LR phase

```bash
cd /root/Exp
# Stop the old training yourself after a completed epoch, then:
bash scripts/resume_fre_replace_v2_unfreeze_all.sh --dry-run
bash scripts/resume_fre_replace_v2_unfreeze_all.sh
# Later resume this NEW phase:
bash scripts/resume_fre_replace_v2_unfreeze_all.sh --resume
```

- Source is the current `fre-replace-v2-adapt-last-uniform5e6-50-v1` LAST
  completed epoch, NOT the older cosine run and NOT epoch32 best. If there
  is not yet a completed epoch in the current phase, use its pinned native
  prepared checkpoint; this fact is printed explicitly.
- Existing total ceiling99 is retained. For example, if50 epochs completed,
  resume at51 and train through99 (49 remaining); do NOT add another50.
- All backbone stages, including early encoder and patch embedding, train.
  The deliberately fixed0.12 cutoff predictor and official reference remain
  frozen. The architecture, task sampling, patch192, BF16 and L1 are unchanged.
- Uniform constant5e-6; preserve model tensors, Adam moments, scheduler and
  loop counters. Previously frozen encoder parameters get Adam states on
  their first real update; existing group order/membership is unchanged.
- Default batch4 x accumulation2 = effective8,3072 draws/epoch,
  768 microbatches/epoch and384 optimizer updates. This is a conservative
  memory choice, NOT a claimed GPU-profile result. Do not run a GPU memory
  benchmark alongside the old training. Optional explicit batch2 or8 keeps
  effective8; changing a prepared recipe requires a fresh tag.
- Separate results/checkpoints under `fre-replace-v2-unfreeze-all-uniform5e6-v1`.
  Historical best is copied separately. Source runs and their code hashes
  are untouched; no process is stopped or automatically resumed by setup.
- On start, assert all intended parameters are trainable and present in Adam.
  On first backward, assert patch embedding and all3 early encoder stages
  actually receive nonzero finite gradients. Every5 epochs report validation
  trends; no automatic LR decay or early stopping.
- Microbatch/worker augmentation changes are not bitwise-continuous, despite
  preserving effective batch, sampler epoch budget and optimizer-update count.
  Recompute the current model on all370 holdout crops; cache only fixed official
  reference metrics. Holdout crops are not standard test-set metrics.

This is full-network fine-tuning, not training from scratch. Whether unfreezing
helps must be compared to the saved partially unfrozen branch, especially rain,
noise, haze and low-light tradeoffs. Fixed-LR repetition does not guarantee
better generalization or replace full-data diversity.
