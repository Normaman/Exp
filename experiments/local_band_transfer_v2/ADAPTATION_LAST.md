# V2 last-checkpoint continuation:20 additional epochs, uniform5e-6

This phase tests under-adaptation, not a new architecture and not guaranteed
convergence. It does not start, stop, or change an existing training process.
Wait for the old run to finish, or stop it yourself, before launching.

```bash
cd /root/Exp
bash scripts/resume_fre_replace_v2_last20.sh --dry-run
bash scripts/resume_fre_replace_v2_last20.sh
```

Default source: `last.ckpt` of
`fre-replace-v2-b8-cache-total50-proposal-50-seed20261201`, resolved on first
preparation. After the source completes50 epochs, 20 ADDITIONAL epochs means
training epochs51 through70. If you stop the source earlier, the ceiling is
the actual completed source epochs plus20. It does NOT rewind to epoch32.
Once prepared, the source is pinned and does not change on resume.
Use `--source best --tag NEW_NAME` only if explicitly restarting from macro-best.

- Separate output: `experiment_checkpoints/fre-replace-v2-adapt-last-uniform5e6-v1`.
- Full native model, Adam moments and step counters retained; group membership
  and trainability unchanged (decoder+latent+frequency; early encoder frozen).
- Intentional LR reset ONLY: ALL THREE groups uniformly `5e-6`.
  Fixed for all20 epochs: no cosine decay, automatic plateau
  rule, or early stop (nonfinite errors still abort normally).
- Batch8/accum1, patch192,3072 draws/epoch,384 optimizer updates/epoch, BF16,
  five-task sampling, noise sigma25, data split, L1 and reference metric cache
  unchanged. Original reference is cached; current model is evaluated every
  epoch on ALL370 fixed holdout crops. This is not standard test-set evaluation.
- Every5 adaptation epochs prints the recent5-epoch mean PSNR delta per task;
  from epoch10 also compares two adjacent5-epoch windows. Raw per-task PSNR,
  SSIM and deltas are persisted in `adaptation-history.json` beside the phase
  config, in addition to the native CSV. No best-selection criterion changes.
- Source historical best is retained, so a non-improving phase does not erase it.
  Source checkpoints/config/code are never overwritten.

Resume the new phase (same settings/tag):

```bash
bash scripts/resume_fre_replace_v2_last20.sh --resume
```

Use a fresh `--tag` if changing LR or budget. To isolate the LR effect, compare
against the same selected source's low-LR continuation under equal update
budgets; comparing only to the frozen official reference cannot prove causality.
Longer repeated reduced-data training does not replace full-data diversity.

The older `resume_fre_replace_v2_adapt.sh` and any prepared best-based phases
are deliberately unchanged. This new launcher does not silently resume them.
