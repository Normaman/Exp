# Batch8 + fixed-reference validation cache

Server `/root/Exp`, prepared2026-12-01. No restoration architecture or training
loss changes. The source is the latest completed batch4 continuation checkpoint,
epoch index7 (eight complete epochs), global_step3072. It is **not** the older
epoch6 checkpoint. The original batch4 directory/configuration remain intact.

```bash
cd /root/Exp
# First launch of the prepared batch8 continuation:
bash scripts/resume_fre_replace_v2_50_b8_cache.sh
# Subsequent interruption, use this NEW run's latest checkpoint:
bash scripts/resume_fre_replace_v2_50_b8_cache.sh --resume
# Print the actual command, without training/writes:
bash scripts/resume_fre_replace_v2_50_b8_cache.sh --dry-run
```

New run: `fre-replace-v2-b8-cache-total50-proposal-50-seed20261201`, under the
usual `experiment_checkpoints/`, `experiment_logs/` and
`experiment_results/fre_replace_v2/` directories. The macro-best from the
source run is copied with unchanged weights and relocated callback paths.

## Unchanged budget and optimizer

Batch8/accumulation1 gives384 microbatches AND384 optimizer updates per epoch,
still3072 sampled images and effective batch8. Patch192, BF16, two CPU workers,
L1, equal-probability five-task sampling with sigma25 only, the scene-grouped
370-sample validation split, seed and trainable scopes are retained. OMP/MKL
threads remain explicitly2.

Model tensors, AdamW moments, current group LRs, native epoch/update counters
and the existing reanchored50-epoch cosine scheduler are copied from epoch8.
**No second LR reanchoring or reset to peak occurs.** Training resumes at
epoch index8 (the ninth epoch), and the ceiling is50 TOTAL epochs, not50 more.
Changing microbatch and restarting workers do not guarantee bitwise-identical
augmentations or floating-point accumulation; the effective budget is retained.

## Cache safety and meaning

Only the fixed official reference model's per-image PSNR/SSIM are cached.
The current model is still evaluated on ALL370 conditions EVERY epoch. Its
PSNR/SSIM, per-task deltas, macro score and best-checkpoint selection use the
same formulas as the original trainer. The current model's outputs/metrics
are never cached. The existing metrics trainer file is unchanged; the cache
is enabled only by the scoped `cached_train` entry point.

The cache namespace includes the official checkpoint SHA256, validation seed,
patch size, precision, task/data/list settings, implementation digests, torch/
CUDA/cuDNN versions, device name, autocast and deterministic/TF32 settings.
Each sample key hashes the actual degraded AND clean tensor bytes, shape and
dtype in CPU data workers, plus the task ID. Thus different haze realizations
sharing a GT/name cannot accidentally share a record. Changes to any input
content or protocol cause a miss/new namespace; malformed or nonfinite cache
files fail explicitly. JSON writes are atomic and preserve float precision.

The unregistered fixed reference is offloaded to CPU between validations.
Once the cache is warm, reference inference is skipped and its weights are
not needed on GPU for training. There is no task label used at inference and
no loss/gradient path through the cache. Auxiliary diagnostic frequency is
unchanged in this revision.

## Verified on the real server

25 regression tests passed locally and on the server. The full370-image
native/cold-cache/warm-cache validation audit produced **zero difference** in
every accumulated PSNR/SSIM/count statistic:

| Validation mode | Seconds | Reference cache |
|---|---:|---|
| Original, no cache |41.68|370 reference forwards|
| First cached pass |41.53|370 misses|
| Warm cached pass |22.10|370 hits, zero misses|

These timings are one audit, not guaranteed future epoch times. The cache
was prepopulated by the audit. A separate disposable Lightning model then
loaded real optimizer moments, ran three batch8 updates on real training
pairs, and completed ALL370 validation samples with370 hits/zero misses.
Peak allocated memory22089MiB, peak reserved23172MiB; no OOM occurred. Memory
headroom remains tight on24GB: this bounded check is not a guarantee against
every later allocator/environment change, and there is no silent batch fallback.

Source checkpoint SHA256 remained
`40a7d1bccb59f61bdc165d3d53bb7a184cb1a8b0ce078d862a463914fc4104de`.
Only disposable model copies received audit optimizer updates. No formal
training was launched, no formal metrics CSV/completion file was written, and
no source checkpoint was modified. Audit details: `cache-audit.json` in the
new result directory. The original run and its configuration were not edited.
