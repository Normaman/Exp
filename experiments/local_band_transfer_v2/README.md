# Full FreRefine replacement: local cross-band restoration (V2)

This version replaces `frequency_refine` at **all three** AdaIR frequency
scales. It does not keep or call the legacy `FreRefine` implementation. The
outer AdaIR encoder/decoder, the input FFT split, low/high cross-attention,
`channel_cross_agg`, and the final residual path remain unchanged.

At each scale, the replacement:

1. applies a critically sampled 2-D Haar transform to the current restoration
   feature, yielding LL/LH/HL/HH value bands;
2. computes local, position-dependent compatibility between each target band
   and the other three source bands;
3. uses the degraded input and existing low/high guidance as conditioning, but
   transports values only from the current restoration feature;
4. predicts a correction per band, synthesizes it back to the feature grid,
   and passes the result through AdaIR's existing `channel_cross_agg`.

The proposal conditions local transfer on a learned embedding of the degraded
input. The matched `control` uses the same replacement capacity with the input
prompt disabled. The new correction projection is zero-initialized; this makes
the replacement start as identity on the restoration feature, **not** as the
old FreRefine function. Therefore some initial metric loss is possible and
must be measured before treating a training result as evidence for/against the
mechanism. No old-model continuation is required, and no training is launched
by the code changes themselves.

The training launcher defaults to proposal only:

```bash
ADAIR_DRY_RUN=1 bash scripts/run_fre_replace_v2.sh
bash scripts/run_fre_replace_v2.sh --preflight-only
bash scripts/run_fre_replace_v2.sh
```

The control is an explicitly requested ablation (`ADAIR_ARMS=control`). Test
the prompt interventions with:

```bash
bash scripts/evaluate_fre_replace_v2_test.sh /path/to/proposal.ckpt native
bash scripts/evaluate_fre_replace_v2_test.sh /path/to/proposal.ckpt no_prompt
bash scripts/evaluate_fre_replace_v2_test.sh /path/to/proposal.ckpt shuffle_prompt
```

For a mechanism claim, compare proposal with the matched control and verify
that removing/shuffling the prompt changes the output. Inspect Rain100L,
BSD68 sigma-25, dehazing, low-light, and the fixed diagonal-grid regions (e.g.
image 24); do not infer success from the aggregate metric alone.

## Server deployment and exact training recipe

The launcher selects `/root/miniconda3/bin/python` on AutoDL, otherwise the
existing local environment or `python`. `ADAIR_PYTHON` overrides this choice.
On the inspected server the reduced data live in
`/root/autodl-tmp/data_reduced/Train`, with sibling `lists/`. No symlink or
dataset copy is needed. Use `--train-root` and `--lists-root` (or
`ADAIR_TRAIN_ROOT` / `ADAIR_LISTS_ROOT`) to override them. Full data are **not**
selected automatically just because `/root/autodl-tmp/Train` exists.
The inspected base environment lacked Lightning/Rich/pytest; the additional
packages are listed in `requirements-server-extra.txt`. Keep the image's
existing torch/torchvision/CUDA/numpy versions when installing extras.

```bash
cd /root/Exp
# Print commands only, no output files or training:
bash scripts/run_fre_replace_v2.sh --dry-run
# Read a real pair for every task in both train/validation splits, CPU only:
bash scripts/run_fre_replace_v2.sh --preflight-only
# Default: proposal only, 20 epochs, initialize from ckpt/adair5d.ckpt:
bash scripts/run_fre_replace_v2.sh
# Optional matched NEW-module control, then proposal, sequentially:
bash scripts/run_fre_replace_v2.sh --arms control proposal
# Resume the same total-20-epoch run, with optimizer/scheduler state:
bash scripts/run_fre_replace_v2.sh --resume
```

Defaults deliberately retain the previously supplied recipe: patch192,
batch2, accumulation4 (effective batch8), 3072 draws / 1536 batches /
384 optimizer updates per epoch, two workers, BF16 mixed precision, L1 only.
Noise is sigma25 only. Five restoration families each have **20% sampling
probability**, not exact equal counts per epoch (the shared pipeline uses
replacement sampling). The 10% scene-grouped holdout is selected with seed
20261201; this seed is also retained rather than silently reusing the split
from an older seed20261013 experiment.

Trainable scope is Decoder + Latent (including down3_4) + active frequency
parameters + all new FreRefine parameters. The earlier encoder stages are
frozen. Initial LRs are main backbone `2e-6`, existing frequency `5e-6`, new
replacement `5e-5`. **The existing shared trainer uses cosine decay over20
epochs, not constant peak LR.** This deployment adaptation does not change
the optimizer/scheduler algorithm. It does not add FFT loss, AFEM, Star blocks,
TKSA, auxiliary classification, or expert routing. The carrier uses smooth
cutoffs **fixed at0.12**, not learned cutoffs.

Only one macro-best checkpoint plus `last.ckpt` are retained, in
`experiment_checkpoints/fre-replace-v2-proposal-20-seed20261201/` for defaults.
CSV metrics/hparams are in the same-named directory under `experiment_logs/`.
Run recipes are recorded under `experiment_results/fre_replace_v2/`. Existing
runs cannot be overwritten. Use `--resume` with the same tag, epoch ceiling,
arm, code and data lists, or use a fresh `--tag` for a changed recipe. Resume
restarts from the last saved epoch; an interrupted partial epoch is rerun.
If a crash happens before the first checkpoint exists, keep the failed record
and use a fresh tag. No automatic deletion, process stopping, or fitting occurs.
The launch lock and GPU-process check refuse overlapping jobs instead of
stopping them.

The test wrapper also detects `/root/autodl-tmp/test`; use `ADAIR_TEST_ROOT`
for another location. It keeps the existing full-test protocol (sigma25 and
full GoPro with tiled inference). No tests or training are auto-launched by
syncing these files.

### Deployment check, 2026-12-01

Verified on `/root/Exp`, RTX4090: Python3.12.3, torch2.12.1+cu130,
torchvision0.27.1+cu130 (the image's existing framework versions unchanged).
Lightning2.6.6, Rich15.0.0 and pytest8.3.5 were installed; `pip check` passed.
The launcher tests passed (11 tests), as did CPU real-pair checks for all five
tasks in both splits: 3379 unique training pairs and370 validation conditions.
Official checkpoint loading passed. A full-sized proposal BF16 forward/backward
at batch2/patch192 passed with finite outputs/gradients and nonzero gradients
on all three new output projections; peak allocated GPU memory was5637MiB.
No optimizer step, fitting, formal training, or training checkpoint was created.
This smoke test checks execution/memory, not restoration performance.
