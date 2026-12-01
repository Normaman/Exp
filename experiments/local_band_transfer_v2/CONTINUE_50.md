# Batch4 continuation to50 TOTAL epochs

Prepared on the server `/root/Exp` on2026-12-01. The original training process
was stopped with SIGINT; no unrelated process was stopped. Its latest complete
checkpoint is epoch index5 (six complete epochs), global_step2304. The partial
following epoch is not retained. The original run directory/configuration and
its `last.ckpt`/macro-best checkpoint are unchanged.

```bash
cd /root/Exp
# First continuation, from the prepared epoch6 checkpoint:
bash scripts/resume_fre_replace_v2_50.sh
# After a later interruption, resume the NEW run's last completed epoch:
bash scripts/resume_fre_replace_v2_50.sh --resume
# Inspect commands only; no formal training or writes:
bash scripts/resume_fre_replace_v2_50.sh --dry-run
```

New run name: `fre-replace-v2-b4-total50-proposal-50-seed20261201`.
New outputs use this name under `experiment_checkpoints/`, `experiment_logs/`
and `experiment_results/fre_replace_v2/`. The historical macro-best checkpoint
is inherited, so it can remain the selected best until later training exceeds
its score. Its weights are unchanged; only callback paths in the copied
checkpoint are relocated. The original files remain available for rollback.

Changed settings:

- batch2/accumulation4 becomes batch4/accumulation2: effective batch8 unchanged;
-3072 training draws now form768 microbatches, still384 optimizer updates/epoch;
- total training ceiling20 becomes50, including the six completed epochs;
- OMP/MKL threads are explicitly2, not the image's inherited16; override with
  `ADAIR_CPU_THREADS` only when intentionally benchmarking another setting.

Unchanged: model architecture, official initialization provenance, source
weights at the resume point, AdamW moments and step counters, optimizer group
membership, patch192, trainable scope, task sampling, sigma25, data lists,
validation split/seed, precision, L1 loss, and worker count2. There is no new
fitting phase and no switch to full training data. No formal training was
started by preparation.

## Continuous LR extension, not a restart

At the six-complete-epoch boundary the source optimizer LRs are:

- main backbone:1.5877852522924734e-6;
- existing frequency parameters:3.969463130731184e-6;
- new Fre replacement:3.969463130731183e-5.

Those current LRs are retained exactly in the prepared native checkpoint.
The cosine ceiling changes from20 to50. Its base_lrs/optimizer initial_lr
metadata are rebased so the closed form agrees with the retained current LR:

`new_base = eta_min + (current_lr - eta_min) / (0.5*(1+cos(pi*completed/50)))`.

The native chainable scheduler then decreases smoothly to its floor at the
new ceiling. It neither jumps back to the original peak nor silently loads
the old20-epoch schedule. This is a continued/reanchored cosine schedule,
not the counterfactual schedule of a fresh run planned for50 epochs.

The prepared checkpoint retains all model tensors, optimizer moments, update
and epoch-loop counters. Regression tests include an actual tiny Lightning
epoch-end restore with a larger microbatch, verifying the next epoch is run
once and the optimizer-update count is correct. Checkpoint callback paths
are migrated only in the new copies. No global trainer/scheduler code changed.

The original trainer did not checkpoint data-worker RNG. The continuation
advances the weighted sampler past all completed draw budgets instead of
restarting epoch1's sample sequence. Worker augmentations and floating-point
accumulation with the larger microbatch are **not bitwise equivalent** to
uninterrupted batch2 training. The effective training budget is preserved;
identical final metrics are not guaranteed.

## Server checks

The19 launcher/continuation regression tests passed locally and on the server.
A GPU-only benchmark loaded the actual epoch6 checkpoint, used BF16 and the
same trainable scope, performed two warmup and five measured forward/backward
passes per microbatch size, and executed **zero optimizer updates**:

| Microbatch | Images/s | Peak allocated memory |
|---|---:|---:|
|2|9.57|5639MiB|
|4|14.91|11046MiB|

This is approximately1.56x compute throughput. It excludes DataLoader, metric
logging, optimizer updates, validation and checkpoint I/O, so it is not a
guarantee of a1.56x complete-epoch speedup. AdamW states add memory during
actual training; the test's memory figure is not full training peak usage.
