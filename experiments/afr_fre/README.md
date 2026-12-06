# AFRNet-inspired three-scale Fre replacement

This is an **AdaIR adaptation**, not AFRNet official code or a full reproduction.
Reference: [AFRNet, arXiv:2611.20522v1](https://arxiv.org/html/2611.20522v1),
November 2026 preprint. The paper's results do not establish effectiveness for
this five-task model. No claim of a new contribution is made for transplanting
AFRM/SCB alone.

## What is replaced

All three original `fre1/fre2/fre3` computational chains are removed: original
FFT mask, RGB guide convolutions, guide cross-attention, `FreRefine`, and final
`channel_cross_agg`. No V2/V3/V4 trained carrier, Star block, TKSA, soft FFT mask,
expert, task classifier, or hidden parallel legacy recovery branch is used.

The AdaIR encoder, latent, decoder, down/up-sampling, U-shaped skip connections,
refinement, and RGB output head retain their original architecture/weights.
The original **six output gain tensors** are transferred (`para2 -> skip_scale`,
`para1 -> change_scale`). These are an output-scale compatibility interface,
not retention of old attention or frequency operators. The official learned
skip gains average about 0.007 / 0.024 / 0.028; replacing them with one causes
a major feature-scale jump. Transferring gains does NOT preserve the original
Fre function or guarantee a small initial PSNR drop.

```text
encoder1 ── down ── encoder2 ── down ── encoder3 ── down ── enc4
   │                   │                    │                │
   │                   │                    │             latent
   │                   │                    │                │
   │                   │                    │       AFR-Fre1(S=latent,E=enc4)
   │                   │                    │                │
   │                   │                    └── concat ◀── up4_3
   │                   │                           │
   │                   │                  reduce + decoder3
   │                   │                           │
   │                   │                   AFR-Fre2(E=encoder3)
   │                   │                           │
   │                   └────────────── concat ◀─ up3_2
   │                                      │
   │                              reduce + decoder2
   │                                      │
   │                              AFR-Fre3(E=encoder2)
   │                                      │
   └──────────────────────────── concat ◀─ up2_1
                                    │
                         decoder1 + refinement + output
                                    │
                             add input RGB
```

Each AFR-Fre implements:

```text
current S -> Haar LL/LH/HL/HH -> AFRM -> add SCB compensation -> inverse Haar
                                  ▲              ▲                  │
                       local 4x4 mixing       encoder E -> Haar -> ISA│
                                                                   ▼
                S' = skip_scale*S + change_scale*P(reconstructed-S)
```

- AFRM pools the concatenated current subbands to a coarse spatial grid
  (stride4), predicts 16 weights, normalizes over the **source subband**, then
  interpolates the matrix back to subband resolution. `M=(1-alpha)I+alpha*A`;
  each target receives the actual values of other subbands.
- SCB uses band-specific encoder embeddings and an encoder-only, per-head
  **4x4 subband attention**, not HW-by-HW spatial retrieval. Q/K/V are joint
  pointwise/depthwise projections. It adds encoder-derived subband corrections.
  Encoder features are NOT assumed to be clean or semantically reliable.
- Current and reference features are already at the same resolution. The first
  reference is the latent input, not a resized high-resolution encoder tensor.
- Signed wavelet coefficients are retained. The inverse handles odd feature
  sizes by removing analysis padding. No absolute-value frequency conversion.
- `P` starts as a 1x1 identity map. `alpha` starts at0.02 through a sigmoid,
  SCB beta starts at0.02, and SCB output projections are nonzero. This differs
  from the paper's stated zero initialization, deliberately avoiding a blocked
  gradient from simultaneously zero residual scales and zero projections.
- Original convolutional down/up-sampling remains: there is no wavelet
  encoder-decoder hierarchy replacement, AFRBlock replacement, or multi-output
  frequency supervision in this prototype.

Verified locally on CPU:15tests, including signed Haar reconstruction, direct
source-to-target content transfer, nonzero first-backward gradients, reversible
interventions, paired component initialization, strict checkpoint/arm checks,
mixed-precision operator smoke checks, and tiny synthetic checkpoint/resume.
The full model has27,003,455parameters;875,467new operator parameters replace
old Fre computation (this is NOT an875k net parameter increase).

Initial screen on ONE fixed192px validation crop per task, without any optimizer
update: sigma25 −0.0083dB, rain −0.3110dB, haze +0.5548dB, blur +0.5395dB,
low-light −0.2260dB. These are initialization sensitivity examples, NOT task
averages, learned gains, full test results, or proof of structure preservation.
The full370crop initial audit in the offline training script is still needed.

## Launch locally (training is NOT started by installation/import)

```bash
# Read/check paths, print settings; creates no run files and starts no training.
bash scripts/run_afr_fre.sh --dry-run

# Real training/validation pair checks on CPU, no optimizer updates.
bash scripts/run_afr_fre.sh --preflight-only

# Full official-weight forward/backward tests on CPU; no optimizer updates.
/home/ecust/miniconda3/envs/dl/bin/python -m experiments.afr_fre.verify --device cpu

# Optional initial screen: only ONE real validation crop per task, NOT a mean.
/home/ecust/miniconda3/envs/dl/bin/python -m experiments.afr_fre.verify --device cpu --real-pairs

# Main experiment: full AFRM+SCB,20epochs, all remaining backbone unfrozen.
bash scripts/run_afr_fre.sh

# Three component ablations in one sequential queue; original AdaIR NOT rerun.
bash scripts/run_afr_fre.sh --arms afrm scb full

# Resume same tag/recipe and full optimizer state after completed epochs.
bash scripts/run_afr_fre.sh --resume
```

Default settings:

| Item | Setting |
|---|---|
| Initialization | `ckpt/adair5d.ckpt`; original common weights + output gains only |
| Data | `data_reduced/Train`, matching `data_reduced/lists` |
| Tasks | denoise25 / derain / dehaze / deblur / enhance, each probability20% |
| Epoch budget | 3072 weighted samples with replacement; not exhaustive traversal |
| Batch / accumulation | 2 / 4, effective8; 1536 microbatches,384 updates/epoch |
| Patch / precision | 192 / BF16 mixed training; FP32 validation without TF32 |
| Duration | 20epochs,7680 optimizer updates/arm |
| LRs | constant5e-6 for pretrained weights/gains,5e-5 for new operators |
| Loss | L1 for all five tasks, no FFT/FFL/gradient/classification losses |
| Freeze | no frozen model parameters |
| Split | existing scene/group-aware10% holdout; fixed center validation crops |
| Saving | one current macro-best + rolling `last.ckpt`; no task-specific bests |

Use `--batch-size 1 --accumulate-grad-batches 8` if the local GPU runs out of
memory. GPU VRAM throughput has not been benchmarked if another job occupies it.
Use a new tag when changing a recipe, including epochs. Same-recipe resume
restores AdamW moments and epoch-addressable sample/crop/noise draws; it does not
claim cross-device bitwise identity. Do not change microbatch/precision on a
strict resume. CPU unit tests only use tiny synthetic optimizer steps, never
real dataset training. Launchers refuse active GPU compute jobs and do not kill
them.

## Interpretation and logs

The first launch performs a complete initial validation of the370 held-out
crops before any optimizer update. It writes `initial_metrics.json`; this is an
audit, not a functional-fitting stage or an automatic performance gate. Check
initial regression before committing a long run. Every epoch evaluates ALL
held-out crops. Only the fixed official-reference PSNR/SSIM is cached, keyed
by source/code/runtime and exact input-target content; proposal outputs are
always recomputed. Validation crops are not the public test set and their PSNR
must not be presented as full-image test PSNR.

Every5epochs prints two5-epoch window averages when available, and intervenes
on two fixed rain/noise crops per task. It disables recombination/compensation
or shuffles mixing weights/encoder references. These probes show sensitivity,
not causal proof or successful grid protection. They never change native
checkpoint selection. No automatic LR decrease or early stop is installed;
nonfinite losses/gradients raise errors.

For the default full arm:

- `experiment_results/afr_fre/afr-fre-v1/full/console.log`
- `.../configuration.json`, `initialization_load.json`, `initial_metrics.json`
- `.../first_backward.json`, `history.json`, `five_epoch_report.json`
- `experiment_logs/afr-fre-v1-full/version_0/metrics.csv`
- `experiment_checkpoints/afr-fre-v1-full/best-macro-*.ckpt` and `last.ckpt`

Best selection is equal-weight mean PSNR delta over the five tasks against a
fixed official reference, without a regression penalty, task veto, or forced
"balanced" rule. Always inspect per-task regression as well as the mean.

The three arms are component ablations, NOT equal-parameter capacity controls.
They share corresponding initialized module tensors, official common weights,
sample/crop/noise draws, seed and optimizer-step budgets. The existing AdaIR
continuation can be a matched control only if data/split, initialization,
precision, optimizer/LR and update budgets are actually comparable. Additional
capacity controls and independent-seed validation are needed for a paper.

## Test and mechanism interventions

```bash
# Replace with the real best or last checkpoint; saves restored PNGs and metrics.
bash scripts/evaluate_afr_fre.sh experiment_checkpoints/afr-fre-v1-full/last.ckpt

# Disable only recombination at all scales.
bash scripts/evaluate_afr_fre.sh experiment_checkpoints/afr-fre-v1-full/last.ckpt \
  --intervention no_recombination --tasks derain denoise

# Disable only encoder compensation at fre3.
bash scripts/evaluate_afr_fre.sh experiment_checkpoints/afr-fre-v1-full/last.ckpt \
  --intervention no_compensation --levels 3 --tasks derain
```

Default test order: LOL, BSD68sigma25, Rain100L, SOTS, full GoPro. GoPro uses
256tiles/32overlap, other tasks are untiled, RGB metrics and images saved.
Change `ADAIR_TEST_ROOT` or pass `--data-root` when relocating data. Tiled and
untiled GoPro protocols must not be silently mixed in comparisons. Explicit
`--max-images` follows the shared evaluator's FIRST-N rule, not random sampling;
do not label that as the previously agreed random100 protocol. The script
defaults to all images. Each intervention/scale set receives a separate result
name and is included in resume-protocol hashes.

## RTX4090 server preset

From `/root/Exp`, after synchronizing this experiment and checking the GPU is free:

```bash
bash scripts/run_afr_fre_server.sh --dry-run
bash scripts/run_afr_fre_server.sh --preflight-only
bash scripts/run_afr_fre_server.sh
```

This uses the existing REDUCED training set under `/root/autodl-tmp/data_reduced`,
official `ckpt/adair5d.ckpt`, full AFRM+SCB arm,50epochs, batch4/accumulation2,
8workers,768microbatches and384updates/epoch. Effective batch8 and all LRs stay
the same as the local batch2/accumulation4 preset. The default tag is
`afr-fre-4090-v1`; logs are under
`experiment_results/afr_fre/afr-fre-4090-v1/full/console.log`.

The server preset was extended to50TOTALepochs before its first formal launch
on2026-12-03, not50additional epochs. This is19,200optimizer updates. Learning
rates remain constant throughout; the5-epoch reporting rule does not stop
training or reduce LR. The generic/local preset above remains20epochs.

A separate `python -m experiments.afr_fre.probe` can test synthetic CUDA
forward/backward memory with persistent Adam-size buffers. It does not update
parameters or save a model and does not measure data loading or validation.
It refuses an already busy GPU. Run `tmux` if training should survive SSH
disconnection. Installation/synchronization never starts training by itself.

On2026-12-03 the full-unfrozen192px batch8 CUDA probe exhausted the RTX4090's
24GB before the first optimizer update. The server preset therefore uses
batch4/accumulation2; do not assume old frozen/partial-backbone batch8 results
establish memory feasibility for this model.

The server script now uses an interactive foreground entry with a real PTY,
so the native training progress bar is visible while `console.log` is appended.
Run it DIRECTLY, without `nohup`, `&`, `tee`, or output redirection:

```bash
bash scripts/run_afr_fre_server.sh           # fresh run only
bash scripts/run_afr_fre_server.sh --resume  # existing completed-epoch checkpoint
```

This display-only wrapper does not alter the pinned training/model source or
recipe, so an existing50epoch checkpoint resumes with its AdamW state intact.
The wrapper rejects noninteractive stdin/stdout. For surviving disconnects with
the old background entry, use `experiments.afr_fre.run` instead, or run the
foreground command inside a terminal multiplexer. Do not start a second
trainer while the old background job is still running.

## Optional equivalent training runtime (2026-12-03)

Do not edit the pinned recipe/model/operator/training files to enable this.
The separate `fast_runtime.py` adapter preserves every Parameter object/name,
parameter-group assignment and native checkpoint key. It only changes training
execution; evaluation and all interventions delegate to the ORIGINAL forwards.
`lean` removes detached diagnostics that are never used by L1. `grouped` also
packs four independent SCB convolutions into grouped convolutions (algebraically
equivalent, but floating-point kernels may differ and speed is hardware-dependent).
No fused optimizer, TF32, learning-rate, data, batch or update-budget changes.

After the current trainer has stopped at a completed epoch checkpoint:

```bash
# Optional idle-GPU synthetic comparison; NO optimizer updates or model saves.
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /root/miniconda3/bin/python -u \
  -m experiments.afr_fre.benchmark_runtime \
  --output experiment_results/afr_fre/runtime_benchmark.json

# Native last.ckpt + its Adam states, same 50 TOTAL epochs, foreground progress.
bash scripts/resume_afr_fre_server_fast.sh
```

This launcher refuses a busy GPU. It does NOT stop an existing trainer or start
training when synchronized. If GPU benchmarking shows grouped is faster and its
equivalence screen passes, choose it for the FIRST runtime migration with
`bash scripts/resume_afr_fre_server_fast.sh --runtime grouped`. Do not silently
switch backends after that: fast checkpoints record the adapter/entry fingerprint
and reject changed-runtime resumes. `runtime_transitions.json` records the explicit
native-to-fast migration; the original model/recipe hashes remain checked.
Subsequent evaluations load ordinary unchanged model state with the native evaluator.
Synthetic speedups exclude optimizer/data/logging and are not epoch-speed promises.
