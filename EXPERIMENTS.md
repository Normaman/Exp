# AdaIR reduced-data architecture experiment

> **Historical research notebook.** This file records earlier experiments and
> may contain superseded commands or conclusions. It is retained for provenance,
> not as the current run guide. See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for the
> maintained project map and current experiment entry points.

This experiment compares the original model with the performance-oriented
directional-wavelet model. Both commands use the same reduced dataset, sampler,
seed, optimizer, effective batch size, schedule, and number of updates.

The default `original_profile` sampler preserves the effective task mixture of
the complete AdaIR training pipeline after dataset reduction: denoising 43.3%
(14.4% per sigma), deraining 22.4%, dehazing 15.3%, deblurring 9.8%, and
enhancement 9.1%. This replaces the earlier `sqrt_balanced` screen, which
reduced deraining to about 7.4%. Use `--sampling-strategy sqrt_balanced` only
to reproduce those earlier runs.

For a sampling-only ablation on the unchanged original network, run:

```bash
bash scripts/run_sampling_ablation.sh
```

This trains one 40-epoch `original_profile` model and one 40-epoch
`uniform_restoration` model. The latter assigns 20% to each of the five
restoration families and splits the denoising share equally among sigma
15/25/50. All other training settings and the sampled epoch length are equal.

Evaluate the two sampling-ablation checkpoints separately with:

```bash
bash scripts/evaluate_sampling_profile.sh
bash scripts/evaluate_sampling_uniform.sh
```

Both commands save restored PNG images and use full-image inference except for
the high-resolution GoPro task, which uses 256px tiles with 32px overlap.

For a roughly one-hour trend screen per model on the laptop GPU, append the
same options to both training commands:

```text
--epochs 10 --warmup-epochs 1 --patch-size 64 --samples-per-epoch 512
```

Treat this only as a rejection screen. Use the default 128px/40-epoch protocol
below before accepting an improvement.

## 1. Train the original baseline

```bash
python train_experiment.py \
  --model-variant original \
  --run-name screen-v2-original-seed20260909
```

## 2. Train the performance model

```bash
python train_experiment.py \
  --model-variant performance \
  --run-name screen-v2-performance-seed20260909
```

The first directional-wavelet attempt is retained as `performance` for audit
and checkpoint compatibility. Its revised successor uses inverse-Haar spatial
reconstruction, trainable near-identity band gates, and a fixed identity skip:

```bash
python train_experiment.py \
  --model-variant performance_v2 \
  --run-name screen-v2-performance-v2-seed20260909
```

The counterfactual restoration-utility router is available as a separate
research variant. It uses training-only clean targets to supervise spatial
selection among identity/no-correction, local-detail, directional-structure,
and global-photometric experts; inference remains blind and performs one
soft-routed pass:

```bash
python train_experiment.py \
  --model-variant crur \
  --run-name screen-v3-crur-seed20260909 \
  --batch-size 2 \
  --accumulate-grad-batches 4
```

On the 8GB RTX 4060 Laptop GPU, micro-batch 4 still pushes CUDA-reserved
memory over the physical-memory boundary once driver/display memory is
included and becomes dramatically slower. Micro-batch 2 with four-way
gradient accumulation retains an effective batch size of 8 without paging.

CRUR-v2 breaks the uniform-routing deadlock through expert specialization,
confidence-weighted hard counterfactual targets, and staged unfreezing. It
starts from the formal 40-epoch original checkpoint:

```bash
python train_experiment.py \
  --model-variant crur_v2 \
  --init-backbone experiment_checkpoints/profile-original-40-seed20260909/last.ckpt \
  --run-name profile-crur-v2-total60-seed20260909 \
  --epochs 20 \
  --warmup-epochs 2 \
  --batch-size 2 \
  --accumulate-grad-batches 4 \
  --specialist-epochs 3 \
  --router-epochs 3
```

Because this run receives 20 additional epochs after baseline pretraining, a
positive screening result must be checked against an equally fine-tuned
original control:

```bash
python train_experiment.py \
  --model-variant original \
  --init-backbone experiment_checkpoints/profile-original-40-seed20260909/last.ckpt \
  --run-name profile-original-total60-seed20260909 \
  --epochs 20 \
  --warmup-epochs 2 \
  --batch-size 2 \
  --accumulate-grad-batches 4
```

All formal runs can be launched sequentially with:

```bash
bash scripts/run_extended_experiments.sh
```

Base runs now default to 40 epochs, 4 warmup epochs, 1,024 profiled samples
per epoch, micro-batch size 2, four-way gradient accumulation, mixed
precision, and seed 20260909. This gives 512 micro-batches but still 128
optimizer updates per epoch, while staying safely below the 8GB VRAM limit.
Checkpoints are
written every 5 epochs below `experiment_checkpoints/<run-name>/`, with an
additional `last.ckpt` for evaluation or resuming.

Strict deterministic CUDA kernels are disabled for speed. The sampler has its
own seeded generator, so both architectures still receive the same sample-index
sequence. The `original` variant bypasses the mathematically redundant FFT for
feature maps no larger than 128 pixels; `original_exact` retains the byte-for-
byte original implementation for auditing.

## 3. Evaluate the final checkpoints

```bash
python evaluate_experiment.py \
  --ckpt experiment_checkpoints/profile-original-40-seed20260909/last.ckpt \
  --result-name profile-original-40-seed20260909 \
  --tile-size 256 \
  --tile-overlap 32 \
  --tile-tasks deblur \
  --save-images

python evaluate_experiment.py \
  --ckpt experiment_checkpoints/profile-performance-v2-40-seed20260909/last.ckpt \
  --result-name profile-performance-v2-40-seed20260909 \
  --tile-size 256 \
  --tile-overlap 32 \
  --tile-tasks deblur \
  --save-images

python evaluate_experiment.py \
  --ckpt experiment_checkpoints/profile-crur-v2-total60-seed20260909/last.ckpt \
  --result-name profile-crur-v2-total60-seed20260909 \
  --tile-size 256 \
  --tile-overlap 32 \
  --tile-tasks deblur \
  --save-images

python evaluate_experiment.py \
  --ckpt experiment_checkpoints/profile-original-total60-seed20260909/last.ckpt \
  --result-name profile-original-total60-seed20260909 \
  --tile-size 256 \
  --tile-overlap 32 \
  --tile-tasks deblur \
  --save-images
```

The evaluator uses BSD68 at sigma 15/25/50, Rain100L, SOTS, the available
GoPro test subset, and LOL. It writes per-image and summary PSNR/SSIM CSV files
under `experiment_results/<model-variant>/<checkpoint-name>/`.

Add `--save-images` to save lossless restored PNG files under the
`restored_images/<dataset>/` subdirectory. PNG compression defaults to the
faster level 1 and can be changed with `--png-compress-level 0-9`.

Use `--tile-size 256 --tile-overlap 32 --tile-tasks deblur` so only the
high-resolution GoPro task is tiled. BSD68, Rain100L, SOTS, and LOL stay in
full-image mode; tiling SOTS can produce visible exposure seams.

## 4. Compare summaries

```bash
python scripts/compare_metrics.py \
  --baseline experiment_results/original/profile-original-total60-seed20260909/summary_metrics.csv \
  --candidate experiment_results/crur_v2/profile-crur-v2-total60-seed20260909/summary_metrics.csv
```

For CRUR, also inspect the CSV training log. A positive
`utility_oracle_gain` means the experts contain useful complementary
corrections. Route accuracy should rise above the four-way chance level
(25%), while route loads reveal collapse to one expert. These diagnostics
separate an expert-capacity failure from a routing-learning failure.

## 5. Rain-recovery continuation ablation

The 40-epoch reduced run contains only about 9,200 deraining crops, compared
with roughly 3.6 million in the original 150-epoch repeated-data schedule.
Use the continuation ablation to add training signal without restarting the
backbone:

```bash
# Recommended candidate: 40% rain, hard rain crops, region and gradient losses.
bash scripts/run_rain_recovery_ablation.sh aware

# Equal-duration continuation without rain-specific changes.
bash scripts/run_rain_recovery_ablation.sh control

# Run both sequentially.
bash scripts/run_rain_recovery_ablation.sh all
```

Both runs initialize from
`sampling-profile-original-40-seed20260909/last.ckpt`, use 30 continuation
epochs, 2,048 samples per epoch, the same effective batch size and a reduced
learning rate of 1e-4. The aware run selects the strongest of four candidate
rain crops and adds supervised rain-region and gradient losses. Non-rain tasks
retain their original relative sampling proportions.

Evaluate Rain100L and save outputs with:

```bash
bash scripts/evaluate_rain_recovery.sh aware
bash scripts/evaluate_rain_recovery.sh control
```

Training CSVs now contain `train_l1_<task>` columns plus
`rain_region_loss`, `rain_gradient_loss`, and `rain_changed_fraction`, making
it possible to detect rain-task stagnation even when the aggregate loss falls.

To measure the unprocessed input baseline without loading a checkpoint:

```bash
python evaluate_experiment.py --identity-baseline
```

## 6. Official-checkpoint CRUR-v3

The first official-checkpoint CRUR-v2 run stayed effectively inactive
(`residual_scale=-0.00119`, local oracle gain about `3.6e-5`). CRUR-v3 is the
controlled follow-up: it keeps the official AdaIR backbone frozen, directly
bootstraps each expert on its matching restoration families, uses independent
bounded expert gates, and routes away from the identity path only when the
measured local error gain exceeds `0.05 / 255`.

Run training offline:

```bash
bash scripts/run_official_crur_v3.sh
```

The 12 epochs are staged as four specialist epochs, three router epochs, and
five joint CRUR-only epochs. Since the AdaIR backbone remains frozen, every
metric change is attributable to the added 99,200 CRUR parameters.

Evaluate the fast subset or the full benchmark with saved PNG outputs:

```bash
bash scripts/evaluate_official_crur_v3.sh quick
bash scripts/evaluate_official_crur_v3.sh all
```

## 7. CRUR-v4 frequency-band expert redesign

CRUR-v3 reproduced the official checkpoint almost exactly because its
feature-space experts rarely proposed a correction better than the identity
path. CRUR-v4 changes the expert mechanism rather than tuning that router:

- the official AdaIR backbone and its three FFT frequency modules are retained;
- detail and directional experts predict direct RGB corrections in the three
  high-frequency Haar bands;
- the photometric expert predicts a smooth low-frequency correction for haze
  and low light, using dilated context and bilinear synthesis to avoid block
  boundaries;
- counterfactual candidates still supervise the blind router, and independent
  zero-initialized gates make the initial network exactly equal to the official
  checkpoint.

The frozen-backbone run has 24 epochs: eight specialist epochs, four router
epochs, and twelve joint router/expert epochs. It adds 610,465 parameters
(about 2.08% of the complete model), so this is a structural ablation rather
than ordinary full-model fine-tuning.

Run the training offline:

```bash
bash scripts/run_official_crur_v4.sh
```

Evaluate in the requested low-light, denoise, derain, dehaze, deblur order;
PNG outputs and incremental metrics are enabled:

```bash
bash scripts/evaluate_official_crur_v4.sh quick
bash scripts/evaluate_official_crur_v4.sh all
```

Compare the full result directly with the official checkpoint:

```bash
python scripts/compare_metrics.py \
  --baseline experiment_results/original/official-adair5d-all/summary_metrics.csv \
  --candidate experiment_results/crur_v4/official-crur-v4-haar-frozen-24-seed20260909-all/summary_metrics.csv
```

Do not call the redesign successful from training loss alone. Before the
router stage, `utility_oracle_gain` should exceed the configured
`0.02 / 255` minimum on a useful fraction of patches. The final claim requires
the frozen-backbone candidate to improve the official checkpoint on repeated
standard-test evaluation, preferably across at least three restoration
families and in the macro average.

## 8. CRUR-v6 decoupled family and utility routing

CRUR-v6 addresses the V5 failure mode in which the global degradation
classifier reached high accuracy while denoise, derain and deblur almost never
won the six-way local oracle. It makes four controlled changes:

- a five-way image-level family prior is multiplied by five independent local
  sigmoid utility gates instead of competing with identity in one softmax;
- training compares identity only with the task-matching expert, preventing an
  unrelated photometric expert from stealing the counterfactual target;
- denoising uses Haar plus spatial residual branches, while deraining and
  deblurring receive multi-scale spatial context and task-specific losses;
- a deterministic scene-grouped 10% validation split selects macro and
  per-family best checkpoints relative to the frozen official backbone.

Train offline with:

```bash
bash scripts/run_official_crur_v6.sh
```

If the formal V6 run is interrupted, resume the complete Lightning state from
the latest periodic checkpoint (the default currently points to epoch 23):

```bash
bash scripts/resume_official_crur_v6.sh
```

An explicit checkpoint can be supplied as the first argument. The resume
script intentionally omits `--init-backbone`, because `--resume` restores the
model, optimizer, scheduler, epoch and callback states together.

This uses 192px patches, equal 20% mass for each restoration family, eight-way
rain crop selection, and enables routed rain-region and gradient objectives in
the joint stage. The official AdaIR backbone stays frozen. Candidate-expert
diagnostics are written to the CSV log as
`utility_candidate_delta_psnr_<task>`, `utility_useful_fraction_<task>`, and
`utility_gate_accuracy_<task>`. Per-task `utility_oracle_gain_<task>` and
`utility_gate_load_<task>` distinguish candidate-capacity failure from an
under- or over-active local gate.

The checkpoint directory contains periodic and `last.ckpt` snapshots plus one
best checkpoint for macro score and each restoration family. Prefer
`best-macro-*.ckpt` for the primary comparison; task-best checkpoints are
diagnostic upper bounds and must not be combined into one reported model.

Evaluate a selected checkpoint while saving images with:

```bash
bash scripts/evaluate_official_crur_v6.sh quick \
  experiment_checkpoints/official-crur-v6-decoupled-balanced-36-seed20260909/best-macro-....ckpt

bash scripts/evaluate_official_crur_v6.sh all \
  experiment_checkpoints/official-crur-v6-decoupled-balanced-36-seed20260909/best-macro-....ckpt
```

After a complete V6 run, an optional weak-expert continuation can preserve the
global classifier and photometric experts while sampling denoise, derain and
deblur at one third each:

```bash
bash scripts/focus_weak_experts_crur_v6.sh <trained-v6-checkpoint>
```

The validation split uses deterministic center patches for fast model
selection. The unchanged standard test sets remain the only source of final
PSNR/SSIM claims.

After training, visualize candidate, gate and validation dynamics with:

```bash
python scripts/visualize_crur_v6_diagnostics.py
```

## 9. DCFR-v1 degradation-conditioned continuous frequency routing

DCFR-v1 targets a limitation inside the official AdaIR backbone rather than
adding another output-space restoration expert. The original hard FFT window
uses integer slice boundaries tied to a constant of 128; on the usual small
decoder feature maps its low-frequency mask is identically zero, and the
integer boundary is not differentiable. DCFR adds three resolution-independent
soft spectral adapters while retaining the complete official FMoM path.

Each adapter predicts an anisotropic continuous low/high partition from a
global degradation token, modulates the two bands with local and channel-wise
priors, and preserves complex phase until inverse FFT. Degradation-conditioned
skip gates can suppress contaminated encoder features before decoder fusion.
Every new output projection and skip gate is zero initialized, so loading
`ckpt/adair5d.ckpt` gives exactly the official AdaIR prediction at epoch zero.

The first controlled run freezes all official parameters and trains only DCFR:

```bash
bash scripts/run_official_dcfr.sh
```

Use `val_delta_psnr_<family>` and `val_score` to select the primary checkpoint.
The base side of every validation comparison is computed by an adapter-free
decoder sharing the same encoder and official parameters. A credible signal is
a positive macro delta for at least three consecutive epochs without any one
family regressing by more than 0.05 dB.

Run the standard-test quick screen and then the complete saved-image test:

```bash
bash scripts/evaluate_official_dcfr.sh quick \
  experiment_checkpoints/official-dcfr-v1-adapter-frozen-30-seed20260909/best-macro-....ckpt

bash scripts/evaluate_official_dcfr.sh all \
  experiment_checkpoints/official-dcfr-v1-adapter-frozen-30-seed20260909/best-macro-....ckpt
```

If the frozen adapter improves the standard-test macro average, the next
ablation sequence is: continuous frequency only, skip purification only, full
DCFR, and full DCFR followed by 6--10 epochs of low-LR decoder/refinement
fine-tuning. Always compare each candidate with `ckpt/adair5d.ckpt` on the same
test inputs and deterministic denoising seed. Repeat the best two settings with
three training seeds before making a final improvement claim.

## 10. DCFR-v2 heterogeneous frequency experts

DCFR-v1 showed that one shared low/high-frequency correction is not a universal
restoration direction: its internal dehaze/deblur gains coincided with losses
on standard-test deraining and denoising. DCFR-v2 therefore assigns five
different residual experts to denoising, deraining, dehazing, deblurring and
low-light enhancement. The experts respectively receive suppressive high-band,
oriented high-band, low-band, detail-band and illumination-prior evidence.
Sparsemax routing and confidence gating return uncertain inputs to the official
path. Denoise and derain routes are also prevented from modifying encoder skip
features.

Train the controlled frozen-backbone stage offline:

```bash
bash scripts/run_official_dcfr_v2.sh
```

The stage uses five epochs of decaying ground-truth route teacher forcing, but
validation and test inference never receive task labels. In addition to L1 and
family classification, a per-sample regression hinge penalizes outputs that
are worse than the frozen official result, and a small residual trust region
discourages destructive changes. Loading the official checkpoint still gives
an exact zero output difference.

Do not automatically enter stage 2. First evaluate the selected stage-1
`best-macro` checkpoint:

```bash
bash scripts/evaluate_official_dcfr_v2.sh quick <stage1-best-macro.ckpt>
```

Proceed only if the standard quick-test macro PSNR is positive and Rain100L
does not regress by more than 0.02 dB. Then initialize a fresh optimizer from
that checkpoint and unfreeze only the decoder/refinement half:

```bash
bash scripts/run_official_dcfr_v2_stage2.sh <stage1-best-macro.ckpt>
```

Stage 2 keeps `ckpt/adair5d.ckpt` as a separate fixed reference for regression
protection and validation deltas; it does not compare against a moving,
fine-tuned base. The final claim still requires the standard full test and at
least three seeds.

## 8. CRUR-v5 hierarchical task experts

CRUR-v4 proved that its low-frequency expert can improve LOL-v1 by about
0.17 dB when used alone, but a scalar gate suppressed the deployed gain to
0.0005 dB. Its combined haze/enhance expert also leaked into Rain100L, while
the Haar-only directional expert learned an almost zero rain correction.

CRUR-v5 therefore uses five separate output-space experts: denoise, derain,
dehaze, deblur, and enhance. A training-only degradation-family objective
supervises an image-level router, while counterfactual restoration utility
supervises a local router with an identity fallback. Off-task leakage loss
teaches every expert to remain neutral on other degradation families. Task IDs
are never passed to the model during inference.

Run the 30-epoch frozen-backbone experiment offline:

```bash
bash scripts/run_official_crur_v5.sh
```

If training is interrupted, resume from the latest complete Lightning
checkpoint without reinitializing the official backbone:

```bash
bash scripts/resume_official_crur_v5.sh
```

After the epoch-17 quick evaluation, the recommended continuation is the
weak-expert-focused branch rather than an unchanged resume:

```bash
bash scripts/resume_official_crur_v5_focused.sh
```

This branch freezes the already accurate global router plus dehaze/enhance
experts, doubles direct supervision for denoise/derain/deblur, removes the
now-unnecessary global classification term, and gives more weight to local
utility and off-task suppression. It writes to a separate checkpoint directory
and refreshes `last.ckpt` every epoch while retaining milestones every three
epochs. Evaluate it with:

```bash
bash scripts/evaluate_official_crur_v5_focused.sh quick
```

The schedule consists of 12 specialist epochs, five router epochs, and 13
joint expert/router epochs. Checkpoints are kept every three epochs to avoid
recreating the large checkpoint accumulation removed after v4.

Evaluate with saved images:

```bash
bash scripts/evaluate_official_crur_v5.sh quick
bash scripts/evaluate_official_crur_v5.sh all
```

In addition to oracle gain and useful fraction, inspect
`utility_global_route_accuracy` and each `utility_global_load_*` column. The
first condition for a meaningful run is high family-routing accuracy without
off-task leakage; the final condition remains a measurable standard-test gain
over `ckpt/adair5d.ckpt`.

## CART-inspired heterogeneous frequency experts (2026-10-13)

`net/model_cart_hetero.py` keeps AdaIR's corrected frequency extraction and
cross-attention. Each routed expert owns an independent pretrained `FreRefine`
plus a zero-output-initialized residual correction (`base + 0.1 * correction`).
There is no second zero gate that would prevent the correction from learning.
The four correction branches have hidden widths 0.25C, 0.5C, 0.75C and C
(minimum 8) and the following inductive biases:

| Expert | Correction input | Spatial mixing |
| --- | --- | --- |
| general | low and high guided features | depthwise 3x3 |
| detail | high and its local high-pass response | depthwise 3x3 |
| context | locally averaged low and low features | depthwise dilated 3x3 |
| direction | high and its local high-pass response | parallel depthwise 1x7 / 7x1 |

These are frequency-guided restoration features after cross-attention, not
pure Fourier coefficients. The branches are not assigned degradation labels.
The global task feature and each scale's pooled low/high features determine
Top-2 selection. This adapts CART's task routing and graded expert capacity;
the frequency-biased corrections are our experimental design, not a CART
reproduction or a proven improvement.

Offline controls, all initialized from `ckpt/adair5d.ckpt`:

```bash
# First separate frequency fine-tuning gains from expert-routing gains.
bash scripts/run_cart_heterogeneous_experts.sh mask

# Optional: repeat the previous homogeneous Top-2 setup with identical settings.
bash scripts/run_cart_heterogeneous_experts.sh homogeneous

# Same graded widths as hetero, but all corrections use the general structure.
bash scripts/run_cart_heterogeneous_experts.sh capacity

# First new candidate: heterogeneous experts at fre2 only.
bash scripts/run_cart_heterogeneous_experts.sh hetero

# Run only after checking fre2 results: shared task feature, separate routers.
bash scripts/run_cart_heterogeneous_experts.sh multiscale
```

The capacity control has nearly, not exactly, the same parameter count as
hetero: the directional depthwise kernels have extra parameters. Both new
variants also add capacity relative to the old homogeneous experts. Do not
attribute any gain over the old experts solely to frequency specialization
without the capacity control. Multiscale adds both parameters and another
restoration location; it is a scale-expansion experiment, not a cost-matched
comparison.

All modes share 30 epochs, seed 20261013, 3072 samples/epoch, uniform restoration
sampling, 192px crops, batch 2 with accumulation 4, shared LR 1e-5, new-module
LR 5e-5, L1 reconstruction, task CE 0.01, balance loss 0.01 and router
temperature 2.5 -> 0.7. Encoder/decoder Transformer blocks stay frozen, while
used parameters of all three frequency modules are fine-tuned. Original
fusion weights use the shared LR; new corrections, routers, cutoffs and task
features use the new-module LR. Multiscale averages the two balance losses,
rather than silently doubling their contribution. Training evaluates all
experts for straight-through gradients; inference evaluates selected experts
only. Thus Top-2 is sparse inference, not sparse training.

Checkpoint directories use
`experiment_checkpoints/cart-frequency-<mode>-30-seed20261013/`.
Existing run directories are rejected to avoid accidental overwriting.
Use `--dry-run` as the second argument to inspect the command without training.
`CART_SEED`, `CART_EPOCHS` (>=4) and `CART_PYTHON` can override defaults; keep
them identical across controls. Use multiple seeds for the final comparison.

Evaluate the selected validation checkpoint with saved images:

```bash
bash scripts/evaluate_cart_adair.sh cart_hetero_top2 quick <best-macro.ckpt>
bash scripts/evaluate_cart_adair.sh cart_hetero_top2 all <best-macro.ckpt>

# Other configurations: cart_mask, cart_expert_top2, cart_capacity_top2,
# cart_hetero_multiscale_top2.
```

The quick test covers complete LOL-v1, BSD68 (three sigmas), and Rain100L.
The full test additionally covers SOTS and GoPro; only GoPro uses tiling.
Do not use test scores to select training checkpoints or tune hyperparameters.

Inspect `cart_router_entropy_<scale>`, `cart_router_topk_margin_<scale>`,
`cart_expert_load_<scale>_<index>`, per-family routes, and
`cart_expert_correction_rms_<scale>_<index>`. The training-only
`cart_expert_disagreement_<scale>` measures normalized between-expert output
variance without forcing experts apart via an extra loss. Nonzero differences,
accurate task classification, or balanced utilization alone do not establish
restoration gains. Standard-test PSNR/SSIM and matched controls remain the
criterion. Local/window routing, a new task encoder, composite degradation
training and extra reconstruction losses are deliberately not introduced in
this first ablation.

## CART single-fre2 experts V2: continue the stronger checkpoint (2026-10-18)

This branch continues the earlier homogeneous `cart_expert_top2`, NOT the
heterogeneous/multiscale experiment. The source is
`experiment_checkpoints/cart-fre2-top2-e4-frequency-30-seed20261013/best-macro-021-0.0243.ckpt`.
Its evaluated gains over the official model were approximately +0.0294 dB on
complete LOL-v1, +0.0119 dB on complete Rain100L, +0.1689 dB on the matched
20-image SOTS subset, and +0.0859 dB on the matched 20-image GoPro subset.
The latter two are not full-test scores. The subsequent multiscale experiment
did not exceed this checkpoint's PSNR on any of the seven evaluated settings.

`net/model_cart_expert_v2.py` preserves the same four independently parameterized
FreRefine experts at fre2, the existing task feature and classifier, and the
three corrected frequency modules. No expert is bound to a degradation label;
no heterogeneity, extra expert scale, local routing, or additional restoration
loss is introduced. The original checkpoint's expert differences and learned
router weights are loaded intact.

The routing-training hypothesis is based on implementation inspection, not a
proven explanation of previous results: old hard dispatch adds unit-amplitude
Gumbel noise before Top-K. Decreasing softmax temperature changes weights but
does not reduce noise in the hard ranking. V2 therefore separates exploration
amplitude from softmax temperature. The initial plan used three dense warmup
epochs and five exploration epochs. An additional review on 2026-10-18 revised
the default: the already trained experts do not require a cold-start warmup,
and the auxiliary balance gradient can overwhelm the reconstruction gradient
at batch size two. Gradient accumulation does not enlarge the batch on which
the balance statistic is computed.

The current recommended 15-epoch continuation uses deterministic sparse Top-2
from epoch zero, no dense warmup, no exploration noise, and balance weight zero.
Expert utilization is still logged, but balanced utilization is not imposed
at the cost of reconstruction. The original learned expert weights, router,
task features, and cutoffs are retained; standard learning-rate warmup remains
two epochs and is separate from the now-disabled dense expert warmup.

| Mode | Model | Balance weight | Dense warmup | Exploration |
| --- | --- | --- | --- | --- |
| control | Original homogeneous Top-2 | 0.01 | none | original unit Gumbel noise |
| stable (default) | Stable Top-2 | 0 | none | none |
| stats | Stable Top-2 + band statistics | 0 | none | none |
| weak-balance | Same as stats | 1e-7 | none | none |
| strong-balance | Same as stats | 0.01 | none | none |
| warmup | Same as stats | 0 | 3 epochs | none |
| explore | Same as stats | 0 | none | amplitude 0.01 -> 0 over 5 epochs |

These optional controls isolate statistics, balance weighting, dense warmup,
and exploration without replacing experts or adding scales. `1e-7` is an
experimental comparison, not a universally optimal coefficient. Monitor
utilization for dead experts when balance is disabled. V2's default balance
weight is now zero in both the CLI and direct experiment constructor; explicit
weights and defaults for older model variants retain their prior behavior.

Training still computes all experts for straight-through routing gradients;
inference dispatches selected experts only. Dense warmup logs actual dense
weights/load instead of claiming sparse utilization. No expert-diversity loss
artificially rewards differing outputs.

The optional statistics router augments the existing logits with a small MLP
using per-channel absolute means and standard deviations of both guided bands
(FP32 statistics, log1p scaling). This retains magnitude/contrast evidence
that signed global averages can miss. Its last layer is zero initialized, so
the source checkpoint's initial deployed output is unchanged. The stable
control does not add this branch and isolates the training-schedule change.

Start with stable and stats offline, from the project root:

```bash
# Recommended: preserve sparse experts; remove noisy/strong auxiliary pressure.
bash scripts/run_cart_expert_v2.sh stable

# Same settings, plus the zero-initialized band-statistics router.
bash scripts/run_cart_expert_v2.sh stats

# Optional equal-budget legacy continuation and one-factor ablations.
bash scripts/run_cart_expert_v2.sh control
bash scripts/run_cart_expert_v2.sh weak-balance
bash scripts/run_cart_expert_v2.sh strong-balance
bash scripts/run_cart_expert_v2.sh warmup
bash scripts/run_cart_expert_v2.sh explore
```

All modes start from the same best-macro-021 weights, reset optimizer and
epoch counters, and use 15 new epochs, shared LR 5e-6, new-module LR 1e-5,
3072 samples/epoch, 192px crops, batch 2 with accumulation 4, and the same L1,
task CE weights. Balance weights differ only as explicitly listed above.
Used frequency parameters are fine-tuned; encoder
and decoder Transformer blocks remain frozen. Official `ckpt/adair5d.ckpt`
remains the fixed validation reference; compare the final selected checkpoint
against both the source checkpoint and the equal-budget control, not just
against the official model. This is fine-tuning from weights, not exact
optimizer-state resumption or evidence of an architecture-only gain.

The seed must remain 20261013 because it also determines the train/validation
scene split and deterministic validation noise. Changing it while continuing
the old checkpoint could introduce previously trained scenes into validation
or previously held-out scenes into training. The script rejects a conflicting
`CART_SEED`. A genuine multi-seed study requires independent full training
chains, not relabeling continuation of one checkpoint as multiple seed runs.

Runs are stored separately under
`experiment_checkpoints/cart-fre2-v2-calibrated1-<mode>-15-seed20261013/`.
Source weights, old results and existing run directories are not overwritten.
Use `--dry-run` as the second argument to inspect a command without running it;
`CART_PYTHON` may select the Python executable. For a fresh run name without
changing the data split, use a new `CART_RUN_TAG` (letters/digits/_/- only).
Earlier pre-review `cart-fre2-v2-<mode>-15-seed20261013` directories, if present,
are not reused.

Evaluate with image output after selecting a checkpoint on validation:

```bash
bash scripts/evaluate_cart_adair.sh cart_expert_v2_top2 quick <stats-best-macro.ckpt>
bash scripts/evaluate_cart_adair.sh cart_expert_v2_top2 all <stats-best-macro.ckpt>

# Stable uses cart_expert_stable_top2; control uses cart_expert_top2.
```

Inspect `cart_expert_active_weights` (2 by default; 4 only in optional dense warmup),
`cart_router_noise_scale` (actual applied exploration, zero in validation),
`cart_router_dense_training`, `cart_router_selection_agreement` (selected-set
overlap with noise-free routing; 1 after exploration), per-family routing,
expert disagreement and validation family deltas. Better routing diagnostics
alone do not prove better restoration. If stats does not beat stable, retain
the smaller stable variant; if neither beats the equal-budget control and
source on matched tests, this continuation hypothesis is not supported.

Both raw `cart_expert_balance_loss` and actually applied
`cart_expert_weighted_balance_loss` / `cart_expert_balance_weight` are logged.
At weight zero the raw diagnostic remains available but contributes no gradient
to training. No gradient-ratio pass is added to normal training, avoiding
extra backward passes and diagnostic overhead on every step.

The separate reproducible gradient audit uses only the held-out split of the
reduced training data, never the standard test sets:

```bash
python -m scripts.diagnose_cart_router --batches 6

# Optionally save one CSV, updated after each diagnostic batch.
python -m scripts.diagnose_cart_router --batches 6 \
  --report experiment_results/router_diagnostics/heldout-gradient-audit.csv
```

It compares raw L1 gradients and balance gradients weighted by 0, 1e-7 and
0.01 at the existing/new router output heads using FP32. No optimizer, Trainer,
weight updates, or checkpoints are created. The heads' `.grad` fields are not
accumulated. Zero reconstruction gradients produce undefined ratios/cosines
rather than fabricated finite values. The large decoder graph is released
between batches. Gradient ratios are local diagnostics, not proof of improved
PSNR or a universal cause of previous performance differences. Final claims
still require matched restoration tests and the controls above.

## Decoder-unfreezing study and subsequent histogram-attention ablation

### Phase A: isolate main-backbone adaptation (ready to run offline)

The immediate question is whether the current expert features are limited by
the frozen pretrained decoder. Do not add histogram attention in the same
first experiment. Every run below uses the same `cart_expert_v2_top2` model
(including the statistics router) and starts independently from
`cart-fre2-top2-e4-frequency-30-seed20261013/best-macro-021-0.0243.ckpt`.
Do not initialize an unfrozen run from the newly trained frozen result: that
would confound unfreezing with an extra training stage/budget.

| ID | Main-backbone trainability | Purpose | Priority |
| --- | --- | --- | --- |
| A0 | Source best-macro-021, no additional training | Previous successful reference | Reuse |
| A1 | Frozen; frequency modules/experts/task/router trainable | Equal-budget continuation baseline | Required |
| A2 | Decoder, refinement and output trainable; encoder/latent frozen | Is frozen decoder adaptation a bottleneck? | Required |
| A3 | A2 plus down3_4 and latent blocks | Does adapting the bottleneck help further? | Optional after A2 |
| A4 | Entire network trainable | Full fine-tune sensitivity; highest forgetting/memory risk | Not first priority |

A1 can reuse the existing `cart-fre2-v2-calibrated1-stats-15-seed20261013`
run if its data, seed, patch size, training budget and losses match this plan.
It is the stats model, NOT the no-statistics stable model. The new frozen
command provides a fresh mirrored control if exact run provenance is needed.
Adding a separate optimizer group for frozen backbone parameters does not
update those parameters or change the frequency/router learning rates.
The completed legacy frozen experiment is neither overwritten nor altered.

Explicit scope semantics:

- `frozen`: no main-backbone updates; used frequency modules and new modules
  still train under `--cart-train-scope frequency`.
- `decoder`: up4_3/up3_2/up2_1, channel reducers, decoder_level3/2/1,
  refinement and output. Patch embedding, encoder_level1/2/3, downsamplers
  and latent Transformer blocks stay frozen.
- `decoder_latent`: decoder scope plus down3_4 and latent. This does NOT
  unfreeze encoder_level3.
- `all`: entire network trainable.
- `legacy` (default): preserves the old `--freeze-backbone` interpretation
  and old optimizer setup when no separate backbone LR is supplied.

Explicit unfreezing requires `--cart-backbone-lr`. Do not combine an explicit
non-frozen scope with `--freeze-backbone`; contradictory options fail early.
The existing DCFR-only `--backbone-train-scope` is a different option.

The shared settings are 15 new epochs, 3072 crops/epoch, patch 192, batch 2,
accumulation 4 (effective batch 8), uniform restoration sampling, seed 20261013,
10% scene-held-out validation, L1 + task CE 0.01, balance weight zero, no dense
expert warmup, no routing noise, two LR-warmup epochs, cosine decay, validation
each epoch and milestones every three epochs. This is 46080 sampled crops and
5760 optimizer updates per run, not 46080 unique images. Learning-rate groups:

| Parameter group | Peak LR |
| --- | --- |
| Original frequency fusion/cross-attention parameters, including cloned experts | 5e-6 |
| Task features/classifier, routers, learned cutoffs and statistics branch | 1e-5 |
| Selected main-backbone parameters | 2e-6 |

The backbone LR is an initial experimental setting, not a guaranteed optimum.
Group membership stays fixed across A1/A2/A3; only selected parameters receive
gradients. `tests/test_cart_decoder_study.py` checks exact scope boundaries,
optimizer grouping, scheduler behavior and that a test update changes the
decoder while leaving frozen encoder weights unchanged.

Run offline from the project directory:

```bash
# A2, recommended next run; A1 may reuse the completed stats experiment.
bash scripts/run_cart_decoder_study.sh decoder

# A1, optional fresh mirrored frozen control.
bash scripts/run_cart_decoder_study.sh frozen

# A3, only after checking the A1/A2 validation comparison.
bash scripts/run_cart_decoder_study.sh decoder_latent

# Inspect a command without starting training.
bash scripts/run_cart_decoder_study.sh decoder --dry-run
```

The script also accepts `all`, but it is not recommended before A2/A3.
Outputs are isolated in
`experiment_checkpoints/cart-fre2-decoder-study1-<scope>-15-seed20261013/`.
Choose another `CART_RUN_TAG` for a new output name, not a new seed. These
runs reset optimizer state from weights; do not resume an old two-group
optimizer checkpoint into the new three-group setup.

Unfreezing can increase GPU memory and runtime. A 2026-10-18 preflight loaded
the actual A0 checkpoint into the full-size A2 model and checked one synthetic
192px/batch2 FP16-autocast forward/backward pass. The model has 10,915,203
trainable parameters, including 7,966,712 decoder-backbone parameters. Peak
PyTorch allocated/reserved memory was 5225.5/5526.0 MiB; a single cold
forward/backward took 10.824 seconds, not a steady-state training benchmark.
Decoder gradients were nonzero, encoder/latent gradients were absent, and
all gradients were finite. No optimizer step or training/checkpoint/log write
was performed. The optimizer's two FP32 moment buffers would add approximately
83.3 MiB; these figures are not a complete training/validation memory bound.
The decoder/V2/calibrated-training unit-test subset also passed (45 tests).
If 192px/batch2 does not fit during the actual run, use
batch1/accumulation8 consistently across the
matched frozen/unfrozen comparisons, retain patch size and samples per epoch,
and restart them as a new tagged experiment rather than silently changing only
one group. Record peak memory, wall time and trainable parameter counts.

### Phase B: histogram attention (design only; not implemented yet)

After A1/A2, introduce a parallel histogram-attention branch inside only the
last TransformerBlock of decoder_level3, before fre2. Preserve the original
attention and FFN weights/names. Zero-initialize the new output projection
only, so the initial deployed function equals A0; do not also zero a gate.
Keep the frequency experts and all Phase-A loss/data settings unchanged.
Do not introduce task-conditioned histogram gates, new FFNs or Pearson loss
in this first structural ablation.

| Group | Histogram branch | Original main backbone | Comparison |
| --- | --- | --- | --- |
| B0 = A1 | No | Frozen | Existing matched control |
| B1 = A2 | No | Decoder trainable | Existing matched control |
| B2 | Yes | Frozen; new branch trainable | Branch-only effect versus B0 |
| B3 | Yes | Decoder trainable; new branch trainable | Branch effect versus B1, interaction versus B2 |

B2/B3 must also start from A0 with the same 15-epoch budget, not from completed
A2 weights, for structural attribution. Their new branches need explicit
adapter classification (trainable even in B2, LR 1e-5), checkpoint missing-key
allowlists, and a zero-output equivalence test. Merely placing a branch under
decoder_level3 and keeping the old freeze rules would incorrectly freeze it
in B2. Only after this comparison consider a second block or degradation-
conditioned branch strength. B2/B3 have no runnable model/script yet; Phase-A
commands do not secretly enable histogram attention.

### Selection and evaluation protocol

Keep official `ckpt/adair5d.ckpt` as the same fixed validation reference for
every group. Select each checkpoint by `val_score`, without standard-test
feedback. Compare validation family deltas against A1, not only against the
official model. As an initial engineering screen, seek a five-family macro
gain of at least 0.01 dB over A1, supported by several nearby validation epochs,
with no family worse by more than 0.05 dB. These are screening tolerances, not
statistical significance thresholds or a reason to change training budget per
group. If A2 has no clear validation benefit, do not assume adding more
unfrozen layers will solve it; finish the planned comparison first.

Evaluate selected A1/A2 checkpoints with the same saved-image evaluator:

```bash
bash scripts/evaluate_cart_adair.sh cart_expert_v2_top2 quick <selected-checkpoint.ckpt>
bash scripts/evaluate_cart_adair.sh cart_expert_v2_top2 all <selected-checkpoint.ckpt>

# Full official/source comparisons are needed if full SOTS/GoPro caches do not exist.
bash scripts/evaluate_official_baseline.sh all
bash scripts/evaluate_cart_adair.sh cart_expert_top2 all \
  experiment_checkpoints/cart-fre2-top2-e4-frequency-30-seed20261013/best-macro-021-0.0243.ckpt
```

The task order is LOL, BSD68 sigma15/25/50, Rain100L, SOTS, GoPro. Use FP32,
noise seed 0, the same crop/metric definitions, and tiling only on GoPro with
256px tiles/32px overlap. CSVs update per dataset and PNGs are saved. Do not
compare full SOTS/GoPro results against a 20-image baseline; matched 20-image
scores are screening results only. Select settings on validation before
examining test scores; do not repeatedly choose variants on the quick test.

Report all seven PSNR/SSIM settings. For a five-family macro metric, average
the three denoising PSNRs first, then give denoise/derain/dehaze/deblur/enhance
equal weight. The evaluator's legacy `macro_average` averages seven dataset
settings, so it is not this five-family score. Do not mix partial/test-subset
scores into a claimed complete-benchmark macro. Report both official and A0
baselines and eventual equal-budget controls; extra fine-tuning alone is not
evidence of architecture innovation. Final robust claims require repeated
independent training chains and complete matched tests.

## Validation-only expert-complementarity audit (2026-10-18)

Before replacing the successful single-fre2 experts, measure whether their
existing differences can improve end-to-end restoration. The new audit uses
the scene-held-out reduced TRAINING split, seed 20261013, fraction 0.10, and
the same deterministic 192px center crops/noise as training validation. It
does not access standard test datasets and never runs an optimizer or Trainer.

```bash
# All 570 held-out crops, defaulting to the decoder-unfrozen best-macro-005.
python -m scripts.diagnose_cart_expert_complementarity --max-per-task 0

# Deterministic short check (at most four crops per noise level/task).
python -m scripts.diagnose_cart_expert_complementarity --max-per-task 4

# Reuse with another native single-fre2 checkpoint; select its exact variant.
python -m scripts.diagnose_cart_expert_complementarity \
  --ckpt <checkpoint.ckpt> --model-variant cart_expert_v2_top2 \
  --report-dir experiment_results/expert_audit/<new-unique-report-name>
```

Reports default to
`experiment_results/expert_audit/<checkpoint-run>/<checkpoint-stem>-validation-all/`.
Existing report directories are rejected rather than overwritten. Each run
records settings, per-crop metrics and summaries, updating metrics after each
completed task and every 25 crops. No duplicate restored PNGs are generated.

The candidate space is the six possible two-of-four expert sets at fre2.
For EVERY set, use the same checkpoint router probabilities renormalized over
that set, exactly as deployment does for its selected pair. "Fixed pair"
therefore fixes expert identities, not image-independent mixing coefficients.
The deployed selection is itself one of these six candidates. Uniform-four
fusion is an additional baseline, not a member of the six-pair oracle space.

The implementation caches the common prefix and four expert responses, but
decodes every mixture through fre2 cross-attention and the actual remaining
decoder. PSNR measures restored RGB images, not intermediate feature error.
The cached current output is checked against the native model forward on the
first held-out sample of every task. The audit runs FP32 without autocast;
its absolute scores need not exactly reproduce mixed-precision validation logs.

`summary_metrics.csv` reports seven task settings, five families, and a
five-family-balanced macro (first average the three denoising setting means).
For each scope it includes current routing, uniform-four, the best fixed pair,
the mean per-image oracle PSNR, and the corresponding gaps. Both best-fixed
pair selection and oracle selection use GT on this same audit set; they are
optimistic diagnostics, NOT deployable test scores or guaranteed trainable
gains. The oracle is an upper envelope only within these six fixed-weight-rule
candidates, not an upper bound over arbitrary mixture weights or new experts.

Interpretation: a small oracle/current gap suggests little remaining headroom
from selecting different existing pairs. A large gap identifies potentially
useful routing headroom, but learning to predict its winners may still fail.
Compare oracle against the best fixed pair as well: one globally superior pair
does not establish input-dependent expert specialization. Expert-response
variance or balanced expert loads alone do not establish restoration benefit.

The utility lives in `utils/cart_expert_audit.py`; its tests cover native-forward
equivalence, parameter/gradient immutability, pair normalization, identical-
expert behavior, deterministic held-out sampling and family-balanced summaries.
Use the diagnostic findings before deciding whether to add residual experts,
specialized frequency supervision or quality-supervised routing; do not change
all three at once or infer a PSNR guarantee from a larger diversity statistic.

The default decoder-unfrozen checkpoint audit completed on all 570 held-out
crops. Oracle-minus-current mean PSNR was 0.0000555 dB for denoising (average
of the three levels), 0.0008175 for deraining, 0.0024443 for dehazing,
0.0002684 for deblurring and 0.0010083 for enhancement. The five-family mean
gap was 0.0009188 dB. Uniform-four fusion improved that mean by only 0.0000506
dB. These results identify very little existing pair-selection headroom under
the fixed weighting rule on this validation split; they do not establish that
the frequency module itself is unnecessary or bound newly trained experts.
Reports are under
`experiment_results/expert_audit/cart-fre2-decoder-study1-decoder-15-seed20261013/best-macro-005-0.0838-validation-all/`.
All seven native-forward checks had zero maximum absolute difference; 570
unique finite metric rows and all 13 summaries were verified. The audit,
decoder-study, V2 and calibrated-training test subset passed (52 tests).

## Common-carrier residual specialists, first implementation (2026-10-19)

This experiment responds to the measured 0.0009188 dB five-family oracle gap
of the previous fixed expert pool. It creates new correction capacity rather
than just optimizing selection of the nearly interchangeable old responses.
It is a proposed AdaIR adaptation, not a paper reproduction or a promised gain.

References and limits of attribution:

- [CoRE-UIR](https://arxiv.org/html/2607.27898): common restoration plus low-rank
  residual experts motivates capacity decomposition. We do NOT implement its
  CLIP prior, prototype router, remote-sensing setup, or full training pipeline.
- [Stochastic Multiple Choice Learning, NeurIPS 2016](https://proceedings.neurips.cc/paper/2016/file/20d135f0f28185b84a4cf7aa51f29500-Paper.pdf):
  per-example error-driven responsibility motivates specialization. Our warmup,
  cyclic exposure, RGB-MSE targets, L1 reconstruction and quality router are
  engineering adaptations, not original sMCL or validated restoration results.

### Architecture and safety

`net/model_cart_residual.py` retains the complete current best V2 checkpoint:
`cart-fre2-decoder-study1-decoder-15-seed20261013/best-macro-005-0.0838.ckpt`.
The main backbone, frequency modules, task encoder and original four experts
are all frozen and stay in evaluation mode. The common carrier includes the
OLD learned Top-2 fusion; it is NOT an averaged or newly invented single expert.
All original state keys remain unchanged, and only `residual_bank.*` may be
missing when initializing. Incomplete official/older carriers are rejected by
the training loader rather than silently random-initializing a missing router.

At fre2, keep its low/high guided features and learned aggregate. Add
`0.1 * sum(weight_k * residual_k(low, high))` to that aggregate BEFORE the old
cross-attention and the remaining frozen decoder. Low/high guided features
after attention are not mathematically pure image Fourier bands. Each new
expert compresses concatenated features to width 24 (192-channel fre2), uses
its own operator, and projects back to 192 channels. Biases are:

- detail: remove a local smoothed component in the bottleneck before DW conv;
- context: pool to one-quarter spatial resolution, process, then upsample;
- direction: sequential horizontal/vertical separable 7-pixel filters;
- photometric: global mean/std-conditioned feature-channel scale and shift.

These are inductive biases, NOT ground-truth task labels or guarantees that
one expert will fix blur/illumination. Earlier heterogeneous experts each had
a full FreRefine plus a correction; here the existing fusion is always shared
and only small residual branches are new. Histoformer/DHSA is deliberately NOT
added in this first experiment, so expert training and operator changes can
be tested separately. It remains a later structure-operator ablation.

Only each expert's output projection is zero initialized. The fixed residual
scale is nonzero. Therefore initialization preserves the carrier function
without blocking the output-projection gradients. The new quality router uses
the frozen task embedding plus per-band absolute mean/std; it never receives
GT, degradation labels, candidate errors or oracle choices at inference.
Its five choices are bypass plus four residual experts. If bypass ranks first,
the correction is EXACTLY zero; otherwise blend the two largest logits using
their renormalized softmax (one may be bypass). A learned bypass is not a
guarantee that every restored image will improve.

### Four controlled offline arms

All start from the SAME completed decoder-study carrier, seed 20261013, scene
split 0.10, 192px patches, 3072 sampled crops per epoch, batch 2 / accumulation
4, 15 new epochs, AdamW new-module LR 1e-5, scheduler warmup 2 starting at 1e-6.
The original held-out scene split is preserved; standard test data never trains
the experts or router. The task head is frozen: no new CE task loss, forced
diversity penalty, strong load-balance loss, extra gradient/Pearson loss, or
main-backbone unfreezing is mixed into this study.

| Mode | New branch parameters | Training / inference |
| --- | ---: | --- |
| `single` | 117,773 | Width-199 single general branch, ordinary L1 |
| `uniform` | 62,472 | Four width-24 operators, ordinary L1 on uniform mixture |
| `specialize` | 62,472 | Error-driven responsibilities after warmup, uniform inference |
| `routed` | 117,773 | Same four operators + 55,301-parameter quality router |

`single` matches the TOTAL added parameters of `routed`, including its router;
they are NOT matched in FLOPs, active capacity, or training time. Total routed
model parameters: 29,236,006; only 117,773 are trainable. The source model's
29,118,233 parameters are unchanged. `uniform`/`specialize` isolate specialist
training at fixed expert capacity. `routed` additionally changes both learned
routing and final mixture fine-tuning, so that comparison alone does not
isolate routing. For routing alone, compare native and uniform counterfactual
outputs of the SAME routed checkpoint with the new audit below.

`routed` stages (epoch indices below are zero-based):

1. Epochs 0–2: rotate one expert per sample. Every expert receives reconstruction
   exposure; zero-initialized ties cannot monopolize assignment to expert zero.
2. Epochs 3–8: score carrier plus four single-expert corrections through the
   REAL decoder, serially without gradients. Choose lowest raw RGB MSE expert
   for reconstruction, except 20% deterministic cyclic exposure. Rotate ties.
   This is error-driven responsibility, not a penalty rewarding output distance.
   Also train the router with soft quality targets over beneficial candidates.
   Relative MSE gain threshold is 1e-4; soft-target temperature is 0.01. If none
   clears the threshold, target bypass. GT errors are training-only.
3. Epochs 9–14: reconstruct using the DEPLOYED deterministic route/bypass and
   train `L1 + 0.01 * quality_cross_entropy`. Candidate scoring still supplies
   router targets. Single-candidate targets are not a Top-2 mixture oracle;
   the actual mixture's RGB reconstruction loss is therefore essential.

`specialize` keeps single-expert responsibilities after warmup, without a
router; its validation always uses uniform mixing, never GT-selected experts.
Original L1 is preserved although responsibility/quality use raw RGB MSE
(PSNR-oriented). This deliberate objective difference is not an exact sMCL
objective and must be evaluated rather than assumed beneficial.

The implementation caches a detached prefix and computes serial no-grad
candidate suffixes, then ONE activation-checkpointed gradient suffix. It does
not retain four end-to-end training graphs. After warmup, each step is more
expensive than `single`/`uniform` because scoring adds five decoder suffixes;
equal epochs/crops are not equal wall-clock budgets. No projected epoch time
should be inferred from a synthetic single-batch preflight.

Run manually in the activated `dl` environment (no training was launched by
the coding assistant):

```bash
# Main proposed method; inspect commands without training by adding --dry-run.
bash scripts/run_cart_residual_experts.sh routed

# Necessary ablations, each a separate run; do not run concurrently on 8 GB.
bash scripts/run_cart_residual_experts.sh single
bash scripts/run_cart_residual_experts.sh uniform
bash scripts/run_cart_residual_experts.sh specialize
```

Output runs are `cart-fre2-residual1-<mode>-15-seed20261013`. Existing checkpoint
or log directories are rejected; use `CART_RUN_TAG=residual2` for a separate
repetition, keeping the scene split seed fixed. Resume an interrupted run via
the printed train command with `--resume <same-run/last.ckpt>`; a full resume
restores optimizer/scheduler/epoch, and cyclic exposure is epoch/minibatch-based.
Do not use `--init-backbone last.ckpt` as a substitute for full resume.

Existing best-macro selection still uses held-out five-family PSNR deltas and
regression penalty relative to the fixed official AdaIR reference. Evaluation
uses the native route at EVERY epoch, including warmup. If best-macro remains
in warmup or never beats the carrier, report that outcome; do not substitute a
GT-routed score or cherry-pick a later task checkpoint. Compare the final model
against BOTH official AdaIR and the unchanged source carrier under identical
full-image/tile settings and exact sample manifests.

### New residual usefulness audit

The old six-pair audit is NOT valid for these new residual experts. Use:

```bash
python -m scripts.diagnose_cart_residual_experts \
  --ckpt experiment_checkpoints/cart-fre2-residual1-routed-15-seed20261013/<best-macro.ckpt> \
  --max-per-task 4

# Remove --max-per-task 4 (default 0) for all 570 held-out crops.
```

This does no training and saves no extra restored images. Its candidate pool
is carrier, four single residuals, ten pairs of bypass-plus-experts, and uniform
four. Pair weights are the same router logits renormalized within the forced
pair (0.5/0.5 in controls). Include current output in the oracle pool. Native
forward equivalence is checked on the first sample of every task. Report
`oracle_minus_base`, `oracle_minus_best_fixed`, `current_minus_base`, and
`oracle_minus_current`, with task and five-family-balanced summaries. A larger
oracle/current gap can mean a WORSE router, not better experts; require higher
absolute quality, input-dependent useful expert strengths, and actual routed
gains against the parameter-matched single branch. Both oracle and best-fixed
choices use this same split's GT: optimistic diagnostics, never deployable test
scores. Audit PSNR clamps FP32 output; training responsibility uses raw MSE.

Reports update every completed task / 25 crops under
`experiment_results/residual_audit/<run>/<checkpoint>-<scope>/`; an existing
report directory is rejected. Final standard evaluation still uses
`evaluate_experiment.py --ckpt <checkpoint> --save-images` with the agreed
tiling protocol; the native checkpoint records its model variant automatically.

Implementation verification (not training results): all 145 tests under
`tests/` passed. The real full-size source checkpoint transferred with only
42 new residual-bank tensors missing and zero unexpected keys; source vs
new-model FP32 initialization outputs were exactly equal on two 192px inputs.
Separate 192px / batch-2 FP16 preflights exercised warmup, specialization and
ACTIVE final Top-2 reconstruction with finite losses/gradients and nonzero
selected output-projection gradients. As in Lightning's 16-mixed training,
the check used GradScaler; unscaled synthetic FP16 backward can underflow and
is not an adequate learning check. Peak allocated memory was about 4.32 GiB,
reserved about 4.54 GiB (PyTorch process only, excluding desktop/other apps).
All carrier parameters were checked unchanged, with no carrier gradients.
No Trainer.fit, optimizer step, new checkpoint or standard evaluation was run.

## Star-style residual operator ablation (2026-10-19)

This is a separate variant and script; the previous residual model and its
checkpoints/results are preserved. Reference:
[StarIR official all-in-one implementation](https://github.com/c-yn/StarIR/blob/main/All_in_One/net/model.py).
We borrow its learned window-frequency response, gated spatial branch,
multiplicative spatial/frequency interaction and CMU. We do NOT replace the
backbone or copy its full StarBlock/DFFN, and this is not a StarIR reproduction.

`net/model_cart_residual_star.py` changes ONLY residual expert index 1 from
`context` to `star`. The four operators are now detail / star / direction /
photometric. At the same RNG seed, the initial carrier, other three experts
and router tensors are identical to the previous routed version. The new
expert keeps the same outer normalization, width-24 bottleneck and zero-output
projection. Inside its bottleneck:

1. Project/depthwise-process features into frequency and spatial branches.
2. Partition frequency features into 8x8 windows; FP32 rFFT, learned real
   per-channel frequency response (initialized to ones), FP32 inverse FFT,
   restore coordinates, and channel LayerNorm.
3. Gate spatial features with a depthwise-convolution sigmoid, multiply by
   the frequency features, apply identity-centered learned global channel
   modulation, and project.
4. Pass through the same GELU/zero-output projection as the other residual
   experts and add the fixed 0.1-scaled correction before fre2 aggregation.

The frequency response is learned but shared across images. It is NOT a
new degradation-conditioned FFT mask; only the existing quality router is
image-conditioned. Do not call this global spatial attention, an independent
phase predictor, or a demonstrated source of expert complementarity.

One explicit difference from StarIR's original CMU: we use
`Z * (1 + Conv(GAP(Z)))` instead of `Z * Conv(GAP(Z))`. In the full-size frozen
carrier preflight, the latter suppressed the initial Star output-projection
gradient to around7e-9 (norm), versus approximately1e-5 for previous selected
operators on a synthetic loss. Identity centering avoids that extra near-zero
multiplier; this is an initialization adaptation, NOT evidence of improved
restoration quality. It adds no parameters. The outer projection remains zero,
so this change still preserves the carrier's initial output exactly.

### Padding and boundary caveats

At training patch192, fre2 is48x48 and exactly fits the8x8 windows. Evaluation
features need not be multiples of8, even when input RGB dimensions are
multiples of16. Pad feature maps on right/bottom, reflect when legal and
replicate for tiny dimensions; process windows and crop to the exact original
feature size. Width and height fallbacks are independent. No user-visible
RGB crop, resize, or stricter input-multiple requirement is introduced.

Padding is not circular extension, but FFT filtering INSIDE each window still
has periodic boundary behavior. Non-overlapping learned windows can produce
internal seams. A dedicated unit test deliberately demonstrates this using a
DC-only response on a smooth ramp; another compares against literal per-window
FFT filtering. Correct padding is NOT proof that a trained network is free of
artifacts. Inspect image-space32-pixel grid alignment (8 fre2 pixels), tile
boundaries, and smooth sky/walls alongside quantitative PSNR/SSIM. Shifted or
overlapping windows would be another ablation, not silently bundled here.

### Matched runs

The carrier checkpoint, frozen scope, loss, routing/bypass, data split, seed,
15-epoch3/6/6 stages, LR and crop budget are the same as the residual study.
Start BOTH methods from `best-macro-005-0.0838.ckpt`, not a completed new
residual run; otherwise the Star version receives additional training.

| Configuration | Trainable/new parameters | Notes |
| --- | ---: | --- |
| Previous `cart_residual_routed` | 117,773 | Context expert, unchanged control |
| `cart_residual_star_routed` | 121,517 | Only context -> Star operator |
| `cart_residual_star_single` | 121,295 | Width205 single general branch |
| Star uniform/specialize arms | 66,216 | Four experts, no quality router |

Total Star routed model:29,239,750 parameters. The unchanged carrier has
29,118,233 frozen parameters. The new single-branch control differs by222
parameters (0.183%), not an exact match and NOT a FLOP/time match. The old
width199 single control remains unchanged and is not the newly matched control.

```bash
# Proposed operator upgrade (offline, not launched by the assistant).
bash scripts/run_cart_star_experts.sh routed

# Unmodified four-expert method: needed for the actual operator comparison.
# If this run already exists, reuse it; do not overwrite or retrain needlessly.
bash scripts/run_cart_residual_experts.sh routed

# Newly matched single-branch capacity reference.
bash scripts/run_cart_star_experts.sh single

# Optional training-mechanism controls, if needed after the first comparison.
bash scripts/run_cart_star_experts.sh uniform
bash scripts/run_cart_star_experts.sh specialize
```

Add `--dry-run` to any command to print its training arguments without running.
Default new runs are `cart-fre2-star1-<mode>-15-seed20261013`, separate from
`cart-fre2-residual1-<mode>-15-seed20261013`; existing paths are rejected. New
variants are registered in the shared model factory and stored in checkpoint
hyperparameters, so evaluation auto-detects them. Original residual checkpoints
must not be partially loaded as a trained Star bank; use the shared complete
V2 carrier for initialization, and the exact native variant for evaluation.

The existing NEW-residual audit already supports Star checkpoints:

```bash
python -m scripts.diagnose_cart_residual_experts \
  --ckpt experiment_checkpoints/cart-fre2-star1-routed-15-seed20261013/<best-macro.ckpt> \
  --max-per-task 4
```

Drop `--max-per-task 4` for all570 held-out training crops. Same frozen-carrier
and finite-candidate oracle interpretation applies; the old six-pair audit
for the carrier experts is NOT the right audit for these new residuals.
Evaluate actual routed quality against both unchanged carrier and prior
residual method; inspect whether Star has useful per-image advantages, not
merely a larger disagreement or oracle/current gap. Repeated seeds/complete
benchmarks are needed before attributing robust gains or claiming novelty.

Verification: all175 tests under `tests/` passed. Loading the real carrier
produced49 allowed new tensors and zero unexpected keys. FP32 outputs matched
the source exactly for batch2 at192x192 and40x56, including an explicitly
active Star route with zero output projection. Full-size192px / batch2 FP16
GradScaler backward passed all three stages, with no carrier gradients or
parameter changes. Identity-centered CMU gave a Star output-projection gradient
norm around1.1e-6 in the same synthetic setup, versus7.2e-9 before centering;
this only checks learning signal, not trained image quality. Peak allocated
memory was4425.3MiB, reserved4692MiB (PyTorch process only). No formal training,
optimizer step, new checkpoint or benchmark evaluation was launched.

## Star V2: prevent hard-bypass expert starvation (2026-10-19)

V1 diagnosis: all recorded validation epochs used100% bypass. Its epoch8 and
epoch11 checkpoint expert tensors were EXACTLY identical, while six router
tensors changed. The joint stage had stopped training experts because hard
bypass removed their reconstruction gradient. A28-crop held-out audit of the
epoch11 checkpoint showed zero native gain over carrier and only0.00424dB
five-family oracle gain in the tested candidate pool. This is not a full test
benchmark or evidence that StarIR as a whole is ineffective. V1 also lacks a
normal15-epoch finish record: epochs0–12 completed, epoch13 is partial.

The NEW variant `cart_residual_star_v2_routed` fixes training/selection while
keeping V1 code, weights, logs and diagnostics intact. Its four expert operators,
hidden width, carrier, initialization, residual scale and parameter count are
unchanged. Only the quality router and training procedure change. The main
backbone and old frequency/task modules remain FROZEN; decoder unfreezing is
a later independent comparison, not silently mixed into this repair.

### What changes

1. Split the old five-way router into a four-way expert head and an independent
   binary benefit head, sharing the same descriptor/trunk. The expert head
   never competes with a common fifth base class. The benefit head decides
   whether to deploy the ACTUAL current Top-2 mixture. Use hard labels, not
   the previous temperature0.01 soft labels over base plus experts.
2. Candidate scores use raw RGB MSE. Gains above1e-4 relative MSE are positive,
   below-1e-4 are negative; ambiguous gate samples are ignored. Expert CE uses
   the best single expert only when it improves beyond1e-4. Ties rotate. A
   good single expert does NOT imply its predicted mixture is beneficial.
3. Candidate scoring suffixes are FP32 without AMP. All share the same cached
   prefix promoted to FP32; this is not a fully re-encoded FP32 inference pass.
   This reduces comparative scoring quantization when improvements are tiny.
4. Keep expert reconstruction alive in EVERY stage, including batches routed
   entirely to bypass. Continue error-driven assignments plus20% cyclic
   exposure independently of deployed routing. In the joint stage use:
   `L1(native) + 0.5*L1(assigned_expert) + 0.01*(expert_CE + benefit_BCE)`.
   In warmup/specialization, assigned-expert L1 has weight1. CE/BCE start only
   after warmup; no task-label CE or forced output-diversity/balance loss is
   introduced. Total loss cannot be compared numerically to V1's total loss;
   inspect reconstruction and each auxiliary component separately.
5. Inference keeps a real safety bypass: benefit probability<=0.5 gives exactly
   the unchanged carrier, otherwise deploy the two selected expert responses
   with normalized within-pair softmax. Gate probability is NOT a residual
   blending coefficient in native inference. GT never enters forward routing.

Stage lengths remain3 expert warmup /6 specialization /6 joint,15 epochs.
The auxiliary expert path is mandatory and must have positive weight. This
repairs starvation, but does not prove that the operator/pool has enough useful
capacity to produce large gains. If oracle quality remains near carrier,
changing routing alone cannot create the missing recovery ability.

### Validation no longer hides expert learning behind bypass

V2 logs native output vs unchanged carrier, forced (ungated) Top-2 vs carrier,
each single expert vs carrier, a GT-selected best-single diagnostic, bypass
fraction, missed gains and harmful accepts. Per-task native/forced/best-single
and bypass metrics are also logged. All GT-based choices are DIAGNOSTICS;
best-macro still uses ONLY native inference with the existing fixed-official
reference and five-family score. Generic `val_residual_*` means are crop-weighted,
not five-family macros; use the task-specific records to avoid task-count bias.
The forced Top-2 comparison isolates gating, not expert selection quality.

The reusable residual audit supports V2 too. Expert/expert forced pairs use
renormalized four-way logits; bypass/expert counterfactual pairs use soft
benefit attenuation. `ungated` is the current Top-2 without benefit gating and
is NOT called a fixed-identity baseline. Base, singles, pairs, uniform and
current remain in the finite oracle pool. These diagnostic combinations are
not all deployed choices, so do not label oracle gain a deployable score.

### Offline execution and comparison

```bash
bash scripts/run_cart_star_v2.sh --dry-run
bash scripts/run_cart_star_v2.sh
```

New default run: `cart-fre2-star2-routed-15-seed20261013`. Fresh initialization
is from the SAME `best-macro-005-0.0838.ckpt` carrier, NOT the completed V1
expert bank. Keep sampling, held-out scenes,3072 crops/epoch,192px,batch2 /
accumulation4, LR1e-5 and scheduler unchanged. The point is to compare the
repair combination against V1 under the same data/epoch budget; it does not
individually isolate gate factorization, precision and auxiliary reconstruction.
There are extra scoring and gradient/validation suffixes, so compute/time are
NOT equal. No per-epoch time estimate follows from a synthetic preflight.

V2 still has121,517 new/trainable parameters and29,239,750 total. The earlier
Star single-branch control has121,295 (0.183% fewer); capacity controls and
unfreezing are separate comparisons. No parameter-count increase is responsible
for any potential V2 improvement over V1.

The old five-way checkpoint CANNOT be passed as V2 `--resume` or silently
treated as a trained factored router. A true interrupted V2 run can be resumed
by taking the printed command, keeping model/run/seed arguments, and adding
`--resume experiment_checkpoints/<star2-run>/last.ckpt`. This restores optimizer,
scheduler, step and stage. Do not use `--init-backbone last.ckpt` as a substitute.

For the same default V2 run, the shell script also accepts the convenient
`bash scripts/run_cart_star_v2.sh --resume`. With a custom tag, supply the SAME
`CART_RUN_TAG` when resuming. It uses that run's `last.ckpt`, rejects missing
checkpoints and refuses to resume a run already marked normally complete.

```bash
python -m scripts.diagnose_cart_residual_experts \
  --ckpt experiment_checkpoints/cart-fre2-star2-routed-15-seed20261013/<best-macro.ckpt> \
  --max-per-task 4
```

### Rolling checkpoint repair

The installed Lightning callback saves `last` only after an actual top-k save.
The prior `save_top_k=0, save_last=True` callback therefore wrote NO rolling
checkpoint. The shared training script now uses a real `save_top_k=1` callback
with fixed filename `last`, version counter disabled, every epoch. It replaces
one ordinary full `last.ckpt` rather than accumulating epoch files or requiring
a symlink target. Periodic and best checkpoints remain separate and unchanged.
A tiny fake-Trainer test executes the installed callback hooks for three epochs
and verifies a single overwritten last.ckpt with optimizer-state payloads.
No formal image-model training is needed for this regression check.

Normal, non-fast-dev completion additionally writes `training_complete.json`
with requested/completed epochs and global step. An absent marker does not
identify a crash cause; it prevents a partial log from being called a confirmed
normal completion. Existing old runs are not retroactively modified.

Verification: all191 tests passed. Full-size192px / batch2 FP16 GradScaler
backward passed warmup, specialization and joint stages, including both100%
bypass and fully accepted joint routing. The all-bypass joint check still had
nonzero assigned-expert output-projection gradients (roughly1.08e-5 detail and
5.49e-7 Star in this synthetic setup), unlike V1. Peak allocated memory was
4439.1MiB and reserved5114MiB, excluding desktop/other apps. FP32 initialization
matched the real carrier exactly at192x192 and40x56. All carrier parameters
remained unchanged. No formal training, image-model optimizer step, new
experiment checkpoint or benchmark run was launched by the assistant.

## Frequency versus experts: matched three-arm study (2026-10-19)

Entry points: `scripts/run_frequency_expert_ablation.sh` and
`scripts/evaluate_frequency_expert_ablation.sh`. These are NEW experiments;
old Top-2/decoder/Star checkpoints and results are not replaced.

| Arm | Frequency partition | fre2 fusion | Total / trainable parameters |
| --- | --- | --- | --- |
| A: `original` | Original hard integer mask and FFT path, FP32 spectral arithmetic | Original single FreRefine | 28,784,824 / 10,581,794 |
| B: `frequency` | Soft, normalized learned masks at all three scales | Original single FreRefine | 28,809,190 / 10,606,160 |
| C: `experts` | Same masks as B | Four independent cloned FreRefine experts, Top-2 + latent task cue/router | 29,066,896 / 10,863,866 |

All three start from **official `ckpt/adair5d.ckpt`**, NOT a previously
fine-tuned expert carrier. Shared tensors are loaded identically; with the
same seed, B/C also have identical new cutoff initialization. C's four
experts clone the original fusion weights, so C initially matches B in
evaluation, up to numerical rounding. A retains the original function and
need not initially match B/C after changing their masks.

All use the same existing reduced training pool, scene-disjoint10% held-out
split, seed20261013, uniform-restoration sampling,3072 draws/epoch,192px,
batch2/accumulation4,15 epochs and2 warmup epochs. Dataset draw and DataLoader
worker seed generators are independent of differing model-construction RNG
consumption. Sampling is still WITH replacement, not guaranteed image
coverage in one epoch. This does not enlarge or overwrite the dataset.

Decoder weights and active frequency-module weights are trainable in EVERY
arm; encoder and latent stay frozen. The decoder STRUCTURE is unchanged.
Shared frequency LR=5e-6, new cutoff/task/router LR=1e-5, decoder LR=2e-6.
Original unused conv/score/pixel-integer threshold parameters are frozen;
the integer threshold has no useful cutoff gradient. Reconstruction L1 is
the only optimized loss: task CE=0, balance loss weight=0. Task cue in C is
learned through reconstruction, NOT a supervised task classifier. C alone
uses0.01 routing exploration annealed to0 by epoch6, with deterministic
Top-2 in final epochs and all evaluation. It has no extra statistics router,
local modulation or Star residual bank. This clean study is not an exact
repeat of the older task-supervised,30-epoch Top-2 run.

```bash
# Inspect commands only; does not launch training.
bash scripts/run_frequency_expert_ablation.sh all --dry-run
# Offline, run these individually, or use 'all' to run sequentially.
bash scripts/run_frequency_expert_ablation.sh original
bash scripts/run_frequency_expert_ablation.sh frequency
bash scripts/run_frequency_expert_ablation.sh experts
```

Default checkpoint directories are
`experiment_checkpoints/cart-freq-expert-ablation1-decoder-<arm>-15-seed20261013/`.
Fresh runs reject existing checkpoint/log destinations. Interrupted runs use
the SAME arm's `--resume` (e.g. `experts --resume`); initialization and resume
flags are mutually exclusive. Optimizer/scheduler/epoch are restored, but
custom sampler/worker RNG trajectories are not checkpointed: an interrupted
resume is not guaranteed bitwise equivalent to an uninterrupted run.

`CART_ABLATION_TAG=<new-tag>` creates a new study. Optional
`CART_ABLATION_SCOPE=frozen` freezes the decoder in ALL three arms; do not
mix scopes when interpreting differences. Run one GPU job at a time; do not
launch these alongside an already-running Star experiment on the8GB GPU.

After training, evaluate the unique validation-selected `best-macro` from
each arm using the common full-test protocol (no test-set checkpoint selection):

```bash
bash scripts/evaluate_frequency_expert_ablation.sh all --dry-run
bash scripts/evaluate_frequency_expert_ablation.sh all
```

The evaluation script does not train. It saves PNGs and per-image/summary CSVs
under `experiment_results/frequency_expert_ablation/cart_ablation_<arm>/<run-name>/`.
Order: LOL, three noise levels, Rain100L, SOTS, GoPro. All test images, seed0
noise, FP32; only GoPro uses256px tiles/32px overlap/batch1. This is a TILED
GoPro protocol, not a full-image official result. Use these settings for all
compared methods, including any official checkpoint control. Existing result
directories are protected from overwrite. Each completed degradation updates
its metrics on disk; full GoPro may take a long time. Dry-run evaluation
requires the trained checkpoint files to exist.

Interpret **B minus A** as the frequency-partition package, including the
original empty-low-mask correction: at192px crops, frequency features are
24/48/96px and the original `size//128` yields an empty low mask. This is
not evidence solely for a novel frequency mechanism. The low-query q gradient
is correspondingly zero in a bias-free synthetic original block; do not
claim the entire low-attention output or branch is necessarily zero.
Interpret **C minus B** as the expert PACKAGE (capacity + cue + routing),
not routing alone. Added capacity, exploration and wall-clock compute differ;
only training data/epoch budgets and shared optimization settings are matched.
This three-arm design is conditional on the modified bands, not a complete
factorial study of all frequency/expert interactions. A parameter-matched
single-fusion control and several seeds are needed for stronger attribution.

Report per-task metrics and average the three noise PSNRs first when making
a five-family macro. The evaluator's generic seven-row macro gives denoising
three votes and is not that five-family macro. Record initial untrained A/B/C
scores with the same evaluation protocol if separating mask-induced zero-shot
changes from subsequent learning. No formal training or benchmark evaluation
was launched when preparing this study.

Verification:207 CPU unit/integration checks passed. Loading the real official
checkpoint into full-sized architectures and forwarding a40x56 synthetic CPU
input produced finite outputs: A matched `original_exact` bit-for-bit, and
B/C had maximum absolute difference0 in this check. Tiny synthetic backward
tests verified common trainability/LRs, L1-only objectives, mask behavior and
annealed expert exploration. No GPU preflight was run because the user's
existing Star training occupied the GPU. These checks establish implementation
consistency, not restoration gains or full-resolution memory requirements.

### CUDA AMP compatibility repair after the first attempted run

The first A run failed before its first optimizer step:192px crops produce
24/48/96px feature maps, but the original FFT received FP16 embeddings under
AMP. cuFFT rejects non-power-of-two dimensions in FP16. This was a precision
compatibility failure, not an out-of-memory error or a dataset problem.
The earlier CPU-only verification did not cover this CUDA-specific path.

`AmpSafeOriginalFreModule` now retains the original integer-mask construction
and actual FFT/IFFT (including the empty-low-mask behavior), but executes the
spectral operations in FP32. Conv1 and threshold prediction still follow
the surrounding AMP context, like B/C; no global switch to FP32, crop-size
change, parameter-count change or altered frequency boundary is involved.
`net/model_original.py` itself is untouched. B/C already use FP32 FFT inputs.
FP32 behavior matches the original exactly in tests with empty AND nonempty
masks. CUDA192px regression tests are opt-in:

```bash
ADAIR_TEST_CUDA=1 python -m pytest -q tests/test_frequency_expert_ablation.py -k cuda_amp
```

The failed default run has only `version_0/hparams.yaml`, no checkpoint to
resume. Keep that evidence and start a fresh tag (and use the SAME tag later
for evaluation):

```bash
CART_ABLATION_TAG=freq-expert-ablation1-ampfix bash scripts/run_frequency_expert_ablation.sh all
CART_ABLATION_TAG=freq-expert-ablation1-ampfix bash scripts/evaluate_frequency_expert_ablation.sh all
```

Post-repair verification:214 tests passed, with the opt-in CUDA test skipped
in the regular suite. The separate CUDA regression passed. Full-sized A/B/C
models with the REAL official checkpoint also passed synthetic192px/batch2
FP16 forward and unscaled backward; all outputs, losses and parameter
gradients were finite. Peak allocated GPU memory was5205.0/5212.1/5227.8MiB,
respectively (not full training memory: no Adam states or fixed-reference
model were included). An initial diagnostic with fixed loss scale128
overflowed; the unscaled checks were finite. Keep Lightning's dynamic
GradScaler rather than assuming any fixed large scale is safe. No optimizer
steps, formal training, new experiment checkpoints or benchmark evaluation
were executed during this repair.

### A/B Decoder + Latent unfreezing study

The shared train/evaluate entry points now accept `ab` (A then B only) and
`CART_ABLATION_SCOPE=decoder_latent`. The default scope remains `decoder`;
old trained runs, C's partial run and their evaluation paths are unchanged.

Only the trainability mask changes relative to the completed decoder-only
A/B study. Decoder and frequency modules remain trainable, and `latent.*`
plus its input downsampler `down3_4.*` become trainable. Patch embedding,
encoder levels1/2/3 and the preceding downsamplers remain frozen. Network
structure, frequency-mask behavior and parameter totals do not change.

Both arms must start FRESH from `ckpt/adair5d.ckpt`, not continue from their
completed decoder-only checkpoints. Each gets the SAME15 epochs/5760 nominal
optimizer steps,3072 draws/epoch,192px,batch2/accumulation4, held-out split,
seed and L1-only objective as before. Newly unfrozen latent/down3_4 weights
use the SAME main-backbone LR2e-6 as the decoder; frequency/shared5e-6 and
new cutoffs1e-5 stay unchanged. This isolates scope rather than changing
scope, per-layer learning rates and extra training budget simultaneously.

Run OFFLINE (do not launch another GPU job at the same time):

```bash
export CART_ABLATION_TAG=freq-expert-ablation1-ampfix
export CART_ABLATION_SCOPE=decoder_latent
bash scripts/run_frequency_expert_ablation.sh ab --dry-run
bash scripts/run_frequency_expert_ablation.sh ab
```

`ab` trains A then B sequentially and does NOT train C. New directories:
`experiment_checkpoints/cart-freq-expert-ablation1-ampfix-decoder_latent-<arm>-15-seed20261013/`.
Existing directories are rejected, not overwritten. For an interrupted arm,
use `original --resume` or `frequency --resume` with the same tag AND scope;
multi-arm resume (`ab --resume`) is intentionally rejected. If there is no
`last.ckpt`, do not use resume. This script setup does not start training by
itself when prepared by the assistant.

After completion, evaluate both with PNG outputs under the existing common
full-test protocol (the unique best validation-selected checkpoint per arm):

```bash
# Repeat these exports if this is a NEW terminal.
export CART_ABLATION_TAG=freq-expert-ablation1-ampfix
export CART_ABLATION_SCOPE=decoder_latent
bash scripts/evaluate_frequency_expert_ablation.sh ab
```

To evaluate the OLD decoder-only arms from this terminal instead, explicitly
override `CART_ABLATION_SCOPE=decoder` for that command (only if those results
have not already been saved). Scope selects both checkpoint and result paths;
it is not a test-time change to the trained network.

Keep decoder-only AND decoder+latent A/B results. Compare B-A within EACH
scope first, then compare those two gaps. The previous best-validation
five-family B-A was+0.03736dB; it is a cropped held-out result, not the full
test baseline. A larger matched full-test gap after unfreezing is evidence
consistent with frozen latent features limiting B's gains. If both arms
improve equally, the gain is mainly the expanded fine-tuning scope, not extra
evidence for frequency modeling. One seed is still preliminary; an absolute
gain in B alone cannot answer this attribution question. More trainable
parameters and autograd through the latent also increase memory/compute;
do not assume the old training time or memory footprint remains unchanged.

Verification:219 tests passed; one opt-in CUDA regression was skipped in the
regular suite. Fresh official A/B models additionally passed real CUDA FP16
192px/batch2 forward and unscaled backward under the NEW decoder_latent mask,
with finite outputs/losses/gradients, nonzero latent and down3_4 gradients,
and no encoder-level3 gradient. A now has25,118,130 trainable parameters; B
has25,142,496, an increase of14,536,336 in each arm with unchanged TOTAL model
parameters. With the frozen official-reference model resident on GPU,
peak allocated memory was5577.5/5589.3MiB and reserved5870/5910MiB. This
excludes Adam state and full validation, so it is not a guaranteed training
memory bound. No optimizer steps, formal training, benchmark evaluation,
new experiment weights or result files were produced during preparation.

## One-command complete frequency validation queue

In the existing `(dl)` environment, run ONE command offline:

```bash
bash scripts/run_all_frequency_experiments.sh
```

This is a SERIAL queue, not eight parallel GPU jobs. It covers the full
2x4 matrix below, plus zero-shot official `ckpt/adair5d.ckpt` evaluation:

| Trainability scope | Original A | Fixed-cutoff B0 | Learned-cutoff B | fre2 Top-2 C |
| --- | --- | --- | --- | --- |
| Decoder + frequency | yes | yes | yes | yes |
| Decoder + Latent/down3_4 + frequency | yes | yes | yes | yes |

B0 (`cart_ablation_frequency_fixed`) uses EXACTLY B's architecture, smooth
normalized masks, initialized cutoff0.12 and shared initialization. Its
cutoff-predictor parameters are permanently frozen, so both radii remain0.12.
All other active frequency/decoder parameters train normally. Total model
capacity matches B, but trainable cutoff capacity differs intentionally.
Loading a learned nonzero cutoff head as a purported fixed0.12 model is
rejected. This tests learned vs fixed division, not hard vs soft masks by itself.

All eight training cells use the existing matched15-epoch/3072 draws/192px/
batch2-accumulation4/L1-only protocol and official initialization, unchanged
shared LRs and held-out seed. The C cells remain the existing unsupervised
latent-cue/fre2 four-expert Top-2 design, NOT the entire CART architecture.
This queue does NOT claim to implement proposed LDT conditioning, a new
Histoformer operator, novel specialized experts or a complete StarIR backbone.
Those need separately specified methods/controls before being added.

### Automatic reuse, interruptions and safety

Default study tag: `freq-expert-ablation1-ampfix`; old environment
`CART_ABLATION_SCOPE` does NOT narrow this two-scope queue. The two completed
decoder A/B models are reused after checking their saved hparams,15-epoch/
5760-step completion markers and unique best-macro checkpoint. On the
observed project state this means SIX new training jobs, not retraining A/B.
If latent A/B finish before launching the queue, those will also be reused.
The source experiment's data-image history cannot be retroactively proven
from old checkpoints; reuse assumes those historical reduced datasets are
unchanged, as in the current controlled study.

An interrupted cell with a valid `last.ckpt` resumes optimizer/scheduler and
epoch state. Sampling/worker RNG streams are not fully checkpointed, so
bitwise uninterrupted equivalence is not promised. If only partial logs
exist and NO checkpoint exists (the observed old C first epoch), its logs
are preserved and a fresh `-retry1` tag is allocated. It is never falsely
called resumed, never deleted and never overwritten. The suite manifest
persists the selected run names. Completed cells are skipped on the next
invocation of the SAME one-command entry point.

A workspace lock rejects another simultaneous queue. Startup also rejects
an active `train_experiment.py`/`evaluate_experiment.py`; it never kills a
user process. Do not start unrelated GPU training while this queue runs.
Errors stop the queue rather than silently dropping cells or changing patch
size/budget. Fix the cause and invoke the same command again.

```bash
# Read-only planning: no training, benchmark or experiment output is started.
bash scripts/run_all_frequency_experiments.sh --dry-run
```

Optional `--tag <new-name>` creates a new study. `--scopes` / `--arms` can
restrict a NEW queue, but cannot change an existing suite's matrix in place.
`CART_PYTHON` can choose the installed ML interpreter. Do not use the system
Python without the project's torch/lightning/PyYAML dependencies.

### Full testing, PNGs, per-image resume and reports

After all required training cells complete, the queue automatically evaluates
official+eight models, using each trained cell's validation-selected best
checkpoint. Evaluation is DATASET-major: LOL for every method, then noise15,
25,50, Rain100L, SOTS, finally GoPro for every method. It uses all images in
the supplied test folders, seed0 noise, RGB/FP32, no self-ensemble, with only
GoPro tiled256px/overlap32/batch1. This is NOT a full-frame official GoPro
protocol. All compared models have identical settings. Full GoPro for nine
models is a long queue; no runtime or PSNR gain is guaranteed.

`evaluate_experiment.py --resume-evaluation` (used by the queue) saves PNGs
and atomically updates per-image/summary CSVs after EVERY completed image.
On interruption it validates the checkpoint SHA256, inference source hashes,
test protocol, input/target file metadata inventory and saved PNG existence,
then skips already scored images. Changed checkpoints/settings/data/code
are rejected, not mixed. The inventory uses names/sizes/mtimes rather than
hashing every image byte; edits preserving both size and mtime may evade it.
Missing saved PNGs or malformed duplicate metrics also stop the queue.
Ordinary evaluator calls without this new flag keep their previous behavior,
except CSV writes are now atomic. Old standalone result directories are not
adopted or overwritten by the suite.

Outputs are under
`experiment_results/frequency_validation_suite/freq-expert-ablation1-ampfix/`:

- `suite_manifest.json`: scope/arm/configuration/source/list provenance and
  selected runs; `suite_complete.json` appears ONLY after all63 evaluations.
- `evaluations/<variant>/<model>--<dataset>/restored_images/`: restored PNGs,
  per-image/summary metrics and validated progress/completion manifests.
- `validation_summary.csv`: best held-out score and macro PSNR delta per cell.
- `test_metrics.csv`: each test dataset, denoising-family mean, and the
  FIVE-family macro (noise levels average FIRST).
- `comparisons.csv`: B-A, B0-A, B-B0, C-B for each scope; each model vs
  official; scope effects and `(B-A)_decoder_latent - (B-A)_decoder`.

Reports update after every completed dataset/model piece. A five-family
macro is withheld until ALL seven dataset/noise rows exist, never averaged
from an incomplete subset. These are single-seed comparisons, not proof of
statistical significance or of an individual mechanism beyond its controls.

Verification:228 regular tests passed and one opt-in CUDA test was skipped;
the separate CUDA192px small-architecture forward/backward regression passed
all four arms, including B0. A mocked eight-cell/nine-model queue verified
six missing cells are trained, two completed cells reused, all63 test pieces
scheduled and a second invocation starts zero extra training/evaluation jobs.
Tiny synthetic CPU identity evaluations verified per-image interruption and
resume, PNG preservation and changed-protocol rejection. These are software
checks, NOT real model-training or benchmark results. Actual project dry-run
verified the two historical A/B configurations and selected a preserved-log
retry for old C. No formal training, real benchmark, new experiment weights
or suite output directory was launched/created during preparation.

### Compact checkpoint policy: macro best + last only

After the user's pause, `train_experiment.py` now defaults to
`--checkpoint-policy compact`; the shared frequency runner passes it
explicitly. It saves only ONE validation-selected `best-macro-*.ckpt` plus
ONE rolling `last.ckpt`. Both remain FULL Lightning checkpoints, including
optimizer/scheduler state for actual resume. Single-degradation bests and
periodic milestone checkpoints are disabled, but all per-task PSNR/SSIM
continue to be logged. `--checkpoint-every` applies only to explicit
`--checkpoint-policy legacy`; compact ignores that milestone interval.
Without validation, compact saves just the full rolling last checkpoint.

The macro checkpoint now saves at validation end, before the rolling save
at training-epoch end. This fixes legacy callback order where last.ckpt's
macro-best bookkeeping was one epoch stale. When resuming a legacy last,
`CompactCheckpointResume` removes only retired checkpoint-callback metadata
in memory and recovers the authoritative macro-best callback state from
the UNIQUE existing best-macro file. It does NOT restore that older best
model's weights/optimizer into training, does NOT rewrite existing checkpoint
files, and refuses to guess if multiple macro-best files exist. Model,
optimizer, scheduler, epoch and step still come from the chosen last.ckpt.
Preexisting task-best/milestone files are not automatically deleted.

The paused fixed-cutoff run was checked at epoch1 (second epoch), step768.
Its last.ckpt had macro-best metadata for epoch0/score0.0187 while the actual
unique best file was epoch1/score0.0418. The compatibility hook was verified
against those real files on CPU, preserving all weight/optimizer/scheduler
objects and step768, without any optimizer step or training invocation.

The current suite manifest was backed up as
`suite_manifest.pre-compact-v1.json` BEFORE migration. Its inference/data/
split-list fingerprints were verified unchanged, and only the approved
checkpoint-output policy and corresponding training-source fingerprint were
updated, with an audit record. Jobs/initialization/budgets were not changed.
The queue preserves this migration record on subsequent manifest saves;
unrelated provenance mismatches are STILL rejected. Already completed A/B
are reused; the fixed-cutoff run resumes from last.ckpt. Use the SAME command:

```bash
bash scripts/run_all_frequency_experiments.sh
```

This is a saving-policy change, not a change to restoration architecture,
loss, learning rates, sampler, crop size or precision. The preexisting
checkpoints were preserved; no formal training was launched by the assistant.

Verification:233 tests passed, one opt-in CUDA test skipped. Actual installed
Lightning save hooks were exercised for three synthetic epochs without fit:
only macro-best and last remained, and last held current best metadata plus
optimizer/scheduler payloads. Legacy-resume compatibility and preservation
of suite migration history were checked. The real queue dry-run selected
step768 last.ckpt resume with compact policy and reused completed A/B.

## Isolated HOGformer operator-replacement study

The new implementation lives under `experiments/hog_module_study/`, outside
the old suite's `net/*.py` source inventory. Shared model factory, trainer,
evaluator, frequency operators, and existing suite manifests are unchanged.
Registration is process-local through dedicated entry points. This preserves
the running frequency/expert queue's fingerprints; do not move these modules
into `net/` or edit shared files while that queue is active.

Run all four matched experiments, then full tests with PNGs, in the `(dl)` env:

```bash
bash scripts/run_hog_module_study.sh
```

Read-only preview, training-only, and evaluation-only:

```bash
bash scripts/run_hog_module_study.sh --dry-run
bash scripts/run_hog_module_study.sh --phase train
bash scripts/run_hog_module_study.sh --phase evaluate
```

Rerun the same command to resume from each arm's rolling last checkpoint;
completed arms are verified and skipped. Interrupted first epochs with no
checkpoint are preserved and get an explicit retry run name. Existing code,
data-list, official checkpoint, test-inventory, or protocol mismatches are
rejected, not silently adopted. A workspace lock and active-process check
prevent a second training/evaluation queue from starting alongside the old
GPU job. The assistant did not launch any formal training for this study.

Four arms share the fixed0.12 smooth-band B0, official `ckpt/adair5d.ckpt`
initialization, scene-disjoint validation split/seed20261013, independent
sampler/worker generators,192px crops,3072 with-replacement samples/epoch,
batch2 with accumulation4,15 screening epochs, and L1-only reconstruction.
Decoder+Latent (`down3_4` included) and active frequency parameters train;
earlier encoder stages and cutoff heads remain frozen. No experts, classifier,
HOG loss, Pearson loss, teacher distillation, or parallel old-operator branch
is added. The official reference is used for validation comparisons only.

| Arm | Actual replacements | Total parameters |
| --- | --- | ---: |
| baseline | None; fixed-band B0 | 28,809,190 |
| attention | DHOGSA-derived attention at decoder_level3 blocks0/1 | 28,965,286 |
| diff | DIFF-derived FFN at the same blocks | 28,802,352 |
| both | Both operators at the same blocks | 28,958,448 |

Remaining shared backbone/frequency learning rates are2e-6/5e-6; all
replacement-operator parameters use1e-5, including migrated projections.
Thus comparisons evaluate the replacement plus its adaptation-LR package,
not a mathematically isolated architecture effect. Identical new operators
start from identical seeded tensors in single and combined arms. The baseline
matches existing B0 outputs after loading identical official weights.

The original3C attention projections are expanded as[q,k,q,k,v]; compatible
output projections/temperatures are retained. DIFF projection channels are
mapped by branch, extra channels retain seeded initialization, and its hidden
width is rounded up to a multiple of4. Retired depthwise FFN tensors are
explicitly consumed, not silently discarded by a generic strict=False load.
Native checkpoint loads remain strict, wrong-arm checkpoints are rejected,
and missing common source tensors cause errors. Replacement outputs are NOT
function-equivalent to the original operators; initial quality can fall.
Fifteen epochs are a screening budget, not proof that new operators converge.
A separate longer comparison can be run with a new tag, e.g.
`--tag hog-replace-30-v1 --epochs 30`; extend every arm equally.

These are adaptations of HOGformer revision
`82961767c00140a96698ad24b6c75ba5de69a71e`, `settingIII&IV/net/model.py`,
NOT a full HOGformer reproduction or an established new contribution.
Its MIT attribution/license is retained in `THIRD_PARTY_LICENSE.txt`.
AdaIR's affine LayerNorm is retained. HOG gradient and grouped-attention
statistics run inFP32 under AMP; softmax with the original extra denominator
term is evaluated stably; histogram accumulation is vectorized; inverse
permutations avoid inplace autograd edits. Partial8x8 patches keep padded
slots fixed, preventing sorted real pixels from being cropped away. Gradient
bin/sort indices are discrete, not fully differentiable HOG assignments.

Outputs: `experiment_results/hog_module_study/hog-replace-v1/` contains
validation_summary.csv, test_metrics.csv, comparisons.csv, suite_manifest.json,
and per-model/per-dataset PNGs under evaluations/. Each completed dataset
updates reports. Tests run dataset-major: LOL, noise15/25/50, rain, haze,
blur; official plus four variants. Five-family macro is withheld until all
families are complete, and comparisons include each arm vs B0/official plus
the factorial interaction both-attention-diff+baseline. Only GoPro uses
256px tiles/32overlap; this is NOT the official full-frame GoPro protocol.
Only one best-macro plus one full rolling last checkpoint is saved per arm.

Because registration is opt-in, individual evaluations use the dedicated entry:

```bash
python -m experiments.hog_module_study.evaluate \
  --ckpt experiment_checkpoints/<run_name>/<best-macro-file>.ckpt \
  --tasks enhance denoise derain dehaze deblur --save-images \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur
```

The queue additionally enables per-image resumable evaluation and fingerprints
the isolated sources. Do not use plain evaluate_experiment.py for these new
variants. Reusing an old checkpoint does not restore the custom sampler/worker
RNG streams exactly; a resumed run is not guaranteed bitwise identical to an
uninterrupted run.

Verification:257 tests passed and one opt-in CUDA test was skipped, including
24 new tests for this study. CPU tests cover native roundtrips, official projection migration,
baseline equality, true replacement/trainability/LR groups, L1-only behavior,
AMP finite gradients, padding preservation, matched operator initialization,
all35 mocked test pieces, serial resume/skip and CSV macro/comparison logic.
Real official weights also passed192px CPU BF16 synthetic forward checks for
all full-size models and backward checks for all replacement arms. No optimizer
step, formal fit, new benchmark metric, or new experimental checkpoint was
produced. CUDA memory/throughput is not yet measured because the GPU is busy
with the existing queue.

## Evidence-first mechanism diagnostics (no training)

`experiments/mechanism_audit.py` audits the completed classifier-free
single-fre2 C checkpoint. It caches the shared encoder prefix and four expert
responses, then decodes all six Top-2 sets and an equal-four mixture through
the real remaining decoder. Within each pair, coefficients are the checkpoint
router probabilities renormalized over that pair. The native selection must
match a full model forward on the first image of each task. Metrics include
GT oracle minus current and, crucially, oracle minus the best fixed pair.
Only the latter measures selection diversity beyond choosing one better
constant pair (within the enumerated candidate pool).

The same samples compare an image-space nine-bin HOG descriptor of degraded
and GT images, in nonoverlapping16px cells, against local restoration MSE.
The main distortion is histogram Jensen-Shannon divergence. Reported
statistics are within-image Spearman correlations and partial rank
correlations controlling input MSE, clean gradient energy, brightness, and
gradient coherence. Confidence intervals bootstrap scenes, not thousands of
spatial cells. Magnitude distortion and gradient-error associations are
secondary analyses. GT-flat cells without an orientation are excluded.

Important: the audited C model does NOT consume this HOG descriptor. It is a
candidate-conditioning proxy. Distance from a clean descriptor is NOT by
itself evidence of an unreliable degradation condition; the difference may
contain useful degradation information. Neither raw nor adjusted correlation
identifies a causal effect of conditioning. The selected checkpoint already
used these held-out training scenes for validation: these are exploratory
diagnostics, never independent benchmark results. Oracle/fixed-pair selection
uses GT and is never a deployable improvement claim. This is not a bound on
new expert weights, different mixing coefficients, spatial routing, or new
expert architectures.

Commands in the `(dl)` environment; CPU only, no optimizer/checkpoint writes:

```bash
# Fast candidate-space pilot: up to20 crops/setting,96px (not training crop size).
python -m experiments.mechanism_audit --max-per-task 20 --patch-size 96 --threads 4

# Confirm structure statistics on80 native192px forwards, without six extra decodes.
python -m experiments.structure_audit --max-per-task 20 --patch-size 192 --threads 4

# Full-size joint audit; slower. Set --max-per-task 0 for all570 held-out crops.
python -m experiments.mechanism_audit --max-per-task 20 --patch-size 192 --threads 4
```

The three denoising levels select the same clean scenes. Rain has20 held-out
images, so the default subset includes all of them. Results go under
`experiment_results/mechanism_audit/<UTC timestamp>/` unless --report-dir is
supplied; existing destinations are rejected, not overwritten. Per-image,
per-cell, and task/family summaries are saved incrementally; complete.json
is written only after the requested audit finishes. A stopped192px
single-thread diagnostic directory was preserved as partial, not reused as
a completed report. The assistant did not stop the existing training queue
or launch a competing GPU job.

Tests cover classifier-free/native equality, every forced Top-2 combination,
state/gradient preservation, identical-expert zero headroom, confounder
control, constant/flat descriptors, scene-bootstrap units, and the distinction
between better fixed selection and adaptive selection. These modules are
outside the old queue's source inventory and do not alter its fingerprints.

### First measured evidence (completed C, best epoch11)

The96px pilot completed140 crops (20 per setting across7 settings) and all
six Top-2 candidate sets. The192px native-only structure confirmation
completed80 crops:20 common clean denoising scenes at each of three sigmas,
plus all20 held-out rain images. These are40 independent underlying scenes,
not80 independent scenes. Both use the SAME completed Decoder-only C weights,
not the still-training Decoder+Latent C or a HOG replacement model.

| Task | Mean raw rho,192px | Mean controlled rho,192px | Controlled95% scene-bootstrap CI |
| --- | ---: | ---: | --- |
| denoise15 | -0.6228 | -0.3697 | [-0.4357,-0.3003] |
| denoise25 | -0.5693 | -0.3405 | [-0.4043,-0.2628] |
| denoise50 | -0.4071 | -0.2672 | [-0.3360,-0.1964] |
| rain | +0.1835 | -0.1798 | [-0.2244,-0.1327] |

These results do NOT support the proposed positive relation "greater HOG
distortion causes greater restoration error". Rain's positive unadjusted
association reverses after controls. This does not prove HOG conditions are
harmless: the C checkpoint does not consume HOG, and unmeasured confounders,
mathematical coupling through GT, and conditioning choices remain possible.
Distance to a clean HOG descriptor is not a validated confidence target.

In the96px candidate-space pilot, oracle-current five-family PSNR headroom
was0.0007119dB; oracle-best-global-fixed-pair was0.0006893dB. By family,
oracle-current gaps were noise0.0000305, rain0.0006905, haze0.0015895,
blur0.0005243, low-light0.0007248dB. Native selection was pair_1_3 on all140
crops; nevertheless its concentration did NOT expose meaningful recovery
headroom within the tested fixed-bank candidate pool. This does not rule out
newly trained experts or different coefficient/spatial-routing schemes.

Measured artifacts:

- `experiment_results/mechanism_audit/ablation-c-decoder-best011-pilot20-crop96/`
- `experiment_results/mechanism_audit/ablation-c-decoder-best011-structure20-crop192/`

Each completed directory has settings.json, complete.json, detailed CSVs and
a diagnostic figure. Do not mix the two crop protocols. Interrupted192px
joint-audit directories are partial and must not be treated as complete.
The current evidence supports pausing router-only redesign. Structural
conditioning remains a possible DIRECT-INTERVENTION study after a conditional
model is trained, not justification to implement a confidence/KBA mechanism
now. A future test should keep restoration features fixed and intervene on
the actual consumed conditions, with GT conditions diagnostic-only.

Verification:265 tests passed, one opt-in GPU test skipped. No formal training,
optimizer steps, competing GPU inference or checkpoint writes occurred.

An additional completed192px expert spot check used one crop per setting
(7 crops, not a representative full-size oracle estimate). It verified the
cached/native forward equality for every task and observed five-family
oracle-current headroom0.0004000dB on those particular crops. Artifacts:
`experiment_results/mechanism_audit/ablation-c-decoder-best011-spot1-crop192/`.
This small spot check is only a scale sanity check; it must not be presented
as a full192px audit or combined with the140-crop96px mean. All assistant
diagnostic processes have finished; the preexisting training queue remains
running and its source/data fingerprints were verified unchanged.

## Restoration-state prototype and controlled validation (2026-10-20)

入口：`bash scripts/run_restoration_state_study.sh`。
实现位于 `experiments/restoration_state/`，使用独立的运行时模型注册和训练子类；
没有修改共享 trainer、factory、`net/` 或正在运行的频率/专家实验的源文件。
这是待训练验证的第一版机制原型，不是已经取得提升的结果，也不声称完整复现 DFC-IR。

### 实际实现

保留固定平滑频带 B0 的 AdaIR。三个图像状态位于 decoder level3、
level2、level1/refinement 之后，对192裁块分别为48、96、192像素。
前两个阶段新增 RGB proposal head，最后阶段复用官方 output head。
当前估计、观测和解码特征共同预测一个带符号的修正：

```text
observation_s = resize(input, stage_size)
before_s = observation_s + proposal_s(F_s)
           + tanh(carry_gain_s) * resize(after_(s-1) - observation_(s-1))
delta_s = inverse_basis(P_s(F_s, basis(observation_s), basis(before_s)))
after_s = before_s + delta_s
F_s' = F_s + feedback_s(basis(signal_s))     # 前两个尺度反馈给后续解码
```

`demand` 的 signal 是本次更新前预测的 delta；`band/rgb` 的 signal 是
`after_s - observation_s`，即累计恢复结果相对输入的变化。下一尺度重新估计修正；
不能把已经施加的 delta 称为“更新后真实剩余误差”。`after` 始终是实际 RGB 图像，
频带状态通过固定可逆变换得到，没有把任意隐藏特征命名为干净频带。
Haar 使用 LL/LH/HL/HH 四个带符号子带；RGB 对照使用2×2 PixelUnshuffle，
两者均为12通道，使用同样的预测头和反馈头。通道跨带可交互，不是四个独立专家。

新增 proposal、修正输出层、反馈投影和跨尺度 carry gain 均为零初始化。
carry gain 可学习并用 tanh 限幅，避免把粗尺度已经预测的完整修正无条件叠加到
官方 output head 的完整残差上。FP32 初始最终输出与 B0 完全一致；
B0 与官方原始掩码模型本来就不同，不能声称等价于官方 checkpoint 的原始前向。

所有新增头的 LR 为1e-4，原频率模块5e-6，Decoder+Latent 为2e-6。
固定频带截止参数继续冻结；浅层编码器冻结。没有专家、分类头或退化标签输入。
插值和 Haar 状态运算在 FP32 中进行，卷积使用外部混合精度设置。

### 六组必须怎样比较

| Arm | 状态坐标 / 解码反馈 | 图像阶段监督 | 剩余修正监督 | 主要比较 |
| --- | --- | --- | --- | --- |
| baseline | B0，只有原最终输出 | 无新增 | 无 | 相同训练预算的微调基线 |
| rgb | 打包RGB / 累计图像变化 | 相同 | 0.05 | 与baseline比较整个渐进结构包 |
| band | Haar / 累计图像变化 | 相同 | 0.05 | band−rgb：坐标选择 |
| demand | Haar / 本阶段预测修正 | 相同 | 0.05 | demand−band：反馈来源 |
| no_feedback | Haar / 关闭特征反馈 | 相同 | 0.05 | demand−no_feedback：特征反馈 |
| no_aux | Haar / 本阶段预测修正 | 相同 | 0 | demand−no_aux：修正监督 |

五个渐进模型的参数数量相同，算子路径接近；baseline 更小。
`no_feedback` 保留 RGB 状态更新与带 gain 的图像状态传递，只关闭
修正量注入 decoder 特征的支路。其反馈层仍计算后乘零，名义参数量相同，
但有效可用参数减少，这是该消融的有意变化。
RGB 对照也使用相同的 Haar 修正目标，避免把坐标实验混成不同损失实验。
不能用 demand−baseline 单独证明反馈机制；这个差值也包含容量和阶段监督。
RGB/Haar 是可逆的线性坐标选择，其部分作用可被线性投影重参数化，
不能把“换了小波”本身当成新的表示能力或论文贡献。

训练目标：

```text
L = L1(final_after, GT) + 0.1 * L_deep + lambda_delta * L_delta
L_deep = 0.5 * (mean_s L1(before_s, GT_s)
               + mean_{s=1,2} L1(after_s, GT_s))
L_delta = mean_s L1(Haar(delta_s), Haar(GT_s - stop_gradient(before_s)))
lambda_delta = 0.05，no_aux为0
```

`before` 有独立图像监督；GT仅用于损失、指标和诊断，不进入模型前向。
线性变换下，修正目标与输出频带误差在数值上有直接关系，
其停止梯度改变优化路径；辅助监督本身不能独立证明机制创新。

### 统一训练、续跑与评测

默认每组15轮、每轮3072次有放回采样、192裁块、batch1×累积8，
相同seed20261013和场景隔离10%验证划分，五退化族等概率采样。
所有组从同一个 `ckpt/adair5d.ckpt` 初始化；不借用旧实验选出的最佳权重。
相同官方固定参考、每轮验证、相同 `val_score` 选择标准
（五族平均PSNR增益减2倍负增益平均），每组保留一个best-macro和一个last，
不保存各单退化最优。最后的参考比较仍额外评测未微调的官方模型。

```bash
# 只查看命令；不会启动训练或写入结果
bash scripts/run_restoration_state_study.sh --dry-run

# 串行完成六组训练、五个渐进模型诊断、七个模型标准测试并保存PNG
bash scripts/run_restoration_state_study.sh

# 可选分阶段；中断后重跑同一命令会验证协议并继续
bash scripts/run_restoration_state_study.sh --phase train
bash scripts/run_restoration_state_study.sh --phase audit
bash scripts/run_restoration_state_study.sh --phase evaluate

# 改变统一预算必须使用新tag，不能混用15轮与30轮结果
bash scripts/run_restoration_state_study.sh --tag restoration-state-30-v1 --epochs 30
```

当前训练队列运行时，新脚本会明确退出，避免并发占用GPU。它不等待、
不接管或停止原进程；待原队列完成后再启动。正式训练由用户离线执行。
如果第一轮中断且没有last，原目录保留并使用retry新目录；
有last则恢复模型、优化器、调度器与训练进度。原地修改代码、数据列表、
初始化权重或实验预算会触发清晰的协议不匹配错误，需要新tag。

测试顺序：LOL → BSD68三档噪声 → Rain100L → SOTS → GoPro。
全测试集、RGB、同一噪声seed；全部保存PNG。GoPro统一256块/32重叠、
tile batch1，其余全图。GoPro分块指标不能直接冒充论文全图推理指标。
完成一个模型/退化组合即更新汇总；比较同时提供五族宏平均和七条件平均，
二者不可混用。15轮单seed是筛选预算，论文结论仍需固定划分的多seed
重复和更充分训练；脚本没有把单次提升当成稳定收益。

### 机制检查与判据

每轮验证按退化记录三阶段PSNR、四子带预测修正与真实剩余修正的cosine、
cosine有效比例、剩余误差能量、实际更新带来的MSE变化、carry gain。
零向量的方向记为0并同时记录valid=0，不解释为方向不一致。
跨阶段误差统一到第一阶段的48×48尺度比较，不把分辨率提高当作恶化。
固定4×4公共尺度cell，已恢复阈值为MSE<(2/255)^2，
后续增加超过(1/255)^2记为损伤，同时报告有效“已恢复”cell比例。
这些是诊断，不强制每个位置每个阶段单调改善。

离线诊断默认每种设置20张留出裁块；噪声三档共享相同clean scene排序。
逐图比较正常反馈、置零反馈、将反馈空间平移半幅三种前向，并输出按scene
bootstrap的95%区间。关闭/移位只作用于特征反馈，图像状态传递保留。
这类推理干预会产生分布变化，下降本身不能独立证明特异性；必须结合
训练好的band、no_feedback对照，以及更新方向与实际MSE贡献。
诊断使用选checkpoint的验证集，属于探索性分析，不能称为独立测试证据。

优先观察 demand−band 与 demand−no_feedback，而不只观察是否超过官方：
若只优于baseline、未优于band，证据支持渐进结构或监督收益；
若修正方向学得好但最终不涨，应检查输出重复修正、carry gain、
局部损伤与其他任务回退；若no_aux持平，不能把辅助监督列为有效贡献。
此版本与 DFC-IR 的区别假设是“用于实际图像更新的带符号修正及其反馈”，
而不是“首次从中间图像生成频率引导”。
相关工作：https://arxiv.org/html/2605.17506v1 。

输出：

- `experiment_results/restoration_state/restoration-state-v1-memfix/validation_summary.csv`
- 同目录 `test_metrics.csv`、`comparisons.csv`
- 同目录 `audits/<arm>/per_image.csv`、`feedback_summary.csv`
- 同目录 `evaluations/<variant>/<arm>--<dataset>/` 下的PNG和逐图指标
- `experiment_checkpoints/state-restoration-state-v1-memfix-<arm>-15-seed20261013/`

使用专用评测入口 `python -m experiments.restoration_state.evaluate --ckpt ... --save-images`；
共享的 `evaluate_experiment.py` 不会自动注册这些隔离实验变体。

实现核验：21项专项测试通过；连同既有频率消融、验证队列和HOG模块回归，
共82项通过、1项显式GPU测试跳过。覆盖变换可逆性、初始函数一致、
原版权重迁移、不同arm误载拒绝、修正目标停止梯度、实际输出更新、
反馈干预、梯度/优化器分组、Lightning完整优化器断点恢复、
诊断CSV续跑以及串行队列流程。断点恢复测试仅使用微型网络和随机合成数据。

完整官方宽度模型载入真实官方权重后，192×192 FP32初始前向相对B0的最大差为0。
完整宽度32×40 CPU BF16前向/反向通过；192×192 CPU反向检查被系统终止
（exit137，未完成，当时系统内存紧张），没有占用正在训练的GPU进行补测。
初次实现时GPU192训练峰值显存和耗时尚未实测，后续GPU核验见下文。
参数量：baseline28,809,190，
其余五组各28,830,642（增加21,452）；按指定范围可训练25,139,582。
没有启动正式训练。旧队列训练与推理源指纹均保持不变。

### 首轮 cuDNN 执行失败后的低显存配置

用户首次离线启动在baseline第0轮第7个microbatch附近报
`CUDNN_STATUS_EXECUTION_FAILED`，退出清理时又报CUDA unknown error。
错误发生在未启用新增状态模块的baseline，不能据此认定新模块失效。
检查时没有已保存checkpoint，保留其日志和manifest；
新默认tag为`restoration-state-v1-memfix`，直接重跑相同shell命令即可。
旧`restoration-state-v1`的manifest不与新代码混用。

基础CUDA卷积前向/反向通过。原batch2×4配置使用真实官方初始权重，
在12个192×192合成microbatch、3次优化器更新中未复现异常，
峰值allocated约6.046GB，reserved约6.510GB（十进制GB）。
WSL内核存在较早的显存驻留`-12`失败记录，但不是这次崩溃的直接定位证据；
显存/驱动资源压力是可疑因素，不能把cuDNN execution failed直接等同于OOM。

统一降低六组的单次内存需求：

- train batch=1，accumulation=8；有效batch仍为8，每轮仍384次优化器更新。
- validation batch=1，DataLoader workers=2；裁块192、采样规模、轮次、
  模型结构、冻结范围和学习率不变。
- 显式使用16-mixed；模块训练入口补齐共享脚本原有的
  `torch.set_float32_matmul_precision("high")` 设置。
- 执行配置写入suite manifest，六组一致，避免实验间隐式差异。

`demand`完整模型、真实官方初始权重、192裁块，在GPU上完成
24个合成microbatch（3次优化器更新）及验证阶段指标检查：
峰值allocated约3.229GB，reserved约3.678GB，损失/诊断均有限。
该测量是短程验证，不是长期稳定性保证，也不是正式训练结果。
GPU测试不保存模型权重，不启动用户的正式数据训练队列。

27项专项测试通过，新增六组batch拆分的损失与累积梯度一致性检查。
模型无BatchNorm；FP32检查支持拆分后优化目标的一致性，但GPU混合精度、
不同卷积算法和浮点加法顺序仍可能造成数值差异，不承诺逐位相同。
