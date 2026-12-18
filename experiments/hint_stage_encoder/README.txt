HINT-inspired Stage Encoder V1 — current-only vs cross-layer relation context
===========================================================================
This is an independent ADAPTATION, not official HINT, not a new proven method.
Reference: Devil is in the Uniformity: Exploring Diverse Learners within
Transformer for Image Restoration, ICCV2025.
https://arxiv.org/html/2503.20174v1
https://github.com/joshyZhou/HINT/blob/main/basicsr/models/archs/HINT_arch.py
Inspected upstream blob96326a44dff31671d1053043312eb6038dbc0b70.

Important correction to the preliminary suggestion
-------------------------------------------------
HINT's encoder is FFN-only; HMHA/QKCU are applied in its latent/decoder.
This experiment intentionally migrates the grouping/interaction principles
to the AdaIR ENCODER, as an unproven upstream-representation hypothesis.
It is not a reproduction of HINT's full architecture, layer counts or results.
Original AdaIR E1 has only one attention head: do not claim its multi-head
redundancy has already been established. No source-head redundancy diagnosis
or semantic texture/rain separation has been established by these code tests.

Actual scope
------------
ALL blocks at encoder_level1/2/3 are replaced:4+6+6=16 for the default model.
Each replacement retains a norm/attention residual/norm/GDFN pattern, but
changes the attention to sample-ranked unequal channel groups and head/layer
collaboration. Earlier Star-L2 source blocks ARE replaced as part of this.
Latent8, all decoder/refinement blocks, down/up-sampling, skip fusion, original
Fre1/2/3, soft bands, single TKSA, bottleneck RFEM/AFEM and RGB output remain.
Every source tensor OUTSIDE the three encoder stages is verified bitwise.

At each encoder stage (C=48/96/192):
  input -> block1 -> block2 -> ... -> stage output -> original downsample
             |          ^
             +-- detached channel-relation EMA, reset at next stage/image

At each block:
  normalized feature -> Q/K/V -> per-image correlation ranking
  -> unequal channel groups1:2:2:3 -> within-group channel attention
  -> optional past-relation-conditioned logit update -> value aggregation
  -> undo channel permutation -> nonzero cross-group feature mixer
  -> copied output projection -> residual -> copied GDFN -> residual.

Two SAME-CAPACITY arms, all their parameters have formal restoration paths:
  independent: relation modulator reads CURRENT block relation as context.
  collaborative: block1 uses current; later blocks read previous detached EMA.
This tests HISTORICAL context vs current-only context, not the entire QKCU
against absence of all modulation. It does not separately isolate ranking,
unequal head widths or intra-head mixing, which are common to both arms.
Original-model continuation is NOT repeated. A transplant is not sufficient
paper novelty; identify useful mechanism behavior before expanding ablations.

Differences from upstream implementation
--------------------------------------
No batch-mean ranking/cache; no module-persistent image cache; per-image
correlation uses stable normalization instead of corrcoef NaNs on flat inputs.
EMA uses floating arithmetic. Relations are unpermuted into original channel
index order before storage, then reindexed for the next block's groups.
Equal channel indices across layers still do NOT guarantee semantic alignment.
Cache is reset per FORWARD and per STAGE, detached; no cross-layer cache gradient.
No cache travels across scales, samples, tiles or evaluation calls. Tiled and
full-image inference still use different image context and are not equivalent.

History modulation uses an independent bounded relation-cell MLP, rather than
upstream Conv1d modulators/interpolation. Its readout starts zero; hidden
history gradients open after readout updates. The ordinary attention/value/
GDFN path is nonzero. Intra-group feature mixing starts small/nonzero.
Cache stores detached cosine logits, not upstream resized attention averages.
These deliberate changes must not be attributed to the official HINT results.
The model remains channel-relation based, not pixel-wise spatial confidence.
Grouping may collect rain rather than background; history may spread errors.

Warm start and bounded shared preparation
----------------------------------------
Source is native AFEM-best26, NOT Converse-Fre or failed replacements.
Default server: ckpt/cross-band-kernel-source-afem-best26.pt.
Local fallback: native original best-balanced-025-0.2854.ckpt if still present;
otherwise pass --init-ckpt with the actual native AFEM source. No fallback to
official AdaIR or an incompatible StarIR checkpoint.

Copy norms/GDFN/QKV/output projections from MDTA blocks. For source Star
attention, copy Q/V and initialize K from Q; discard source Star filters.
Average source temperatures to initialize four unequal groups. These mappings
are useful initializations, NOT function-preserving replacement of the encoder.

ONE common <=1024-update fit, independent arm, only replacement encoder
parameters; all history modulators frozen at zero readout. All outside-encoder
tensors frozen. Teacher outputs are original E1/E2/E3 features. Student stages
receive their OWN upstream outputs, not teacher-forced stage inputs.
The objective is normalized E1/E2/E3 feature L1; no training/test GT enters this
migration objective. Select best equal-task feature error on10 fixed train-side
holdout probes. Fit budget is bounded; no endless full-recovery gate.
Both arms load the same prepared float tensors. Initial RGB functions match
because history readouts stay zero; this is NOT equivalence to the source.
Five real pre-update inputs check paired functions, then full370 fixed-crop
validation exposes actual source PSNR/SSIM damage before formal updates.
Fitting/functional recovery are not mechanism gains or structure protection.

Formal training
---------------
Two arms20epochs EACH,40 total arm-epochs, sequential. All ACTIVE parameters
unfrozen, including retained latent/decoder/Fre/AFEM. Fresh AdamW per arm.
Constant LR: mapped encoder/backbone projections/norm/GDFN5e-6; retained Fre
weights1e-5; AFEM/soft-band/TKSA adapters5e-5; new temperature/intra/history5e-5.
No LR decay, automatic early stop, task loss reweighting or extra FFT loss.
Final RGB L1 only; no teacher in the formal loss or inference graph.
Reduced data, five equally sampled task families, noise25 only, seed20261013.
3072 replacement draws/epoch, not full unique-image traversal; effective8,
384 updates/epoch,7680 per arm; patch192; BF16 training/FP32 validation.
Local b2xacc4/workers2; server b8xacc1/workers8. Activation recomputation remains
enabled in training. RTX4090 batch8 VRAM/throughput has not been benchmarked.

Logs and diagnostics
--------------------
Full initial/every-epoch crop PSNR/SSIM, macro vs AFEM source, train-side rain/
noise structure/damage/residue proxies. Proxy masks are not semantic labels.
Every5epochs: recent5 vs previous5 trend, no automatic stop or LR change.
Probe10 rain+10 noise crops: no_intra, identity_ranking, zero_context,
uniform_attention; collaborative also current_only and shuffle_history.
For identical weights, current_only exactly matches the independent function.
Interventions are inference sensitivities, not independent trained ablations.
Report per-stage history update amplitude, context/current difference, feature
mixer amplitude and entropy. First backward each epoch logs active gradients;
nonzero gradients or different attention do not prove restoration improvement.
Public image24/74 remain post-hoc illustrations, never tuning/selecting targets.

User-started commands — never launch on import
--------------------------------------------
Local pair:  bash scripts/run_hint_stage_encoder.sh
Server pair: bash scripts/run_hint_stage_encoder_server.sh
Proposal only: append --arms collaborative (cannot establish history benefit).
Preview: append --dry-run (no results, fitting, inference or training).
Shared fitting + initial audits only: append --prepare-only (does run fitting).
Native epoch-complete resume: append --arms collaborative --resume.
Same config/tag/code/data/source required. Partial epoch is rerun; optimizer
and sampler resume. Existing runs cannot be overwritten. GPU guard never kills.
Foreground progress + persistent console.log. Best-macro + last weights only.

Outputs: experiment_results/hint_stage_encoder/TAG/{independent,collaborative}/
  configuration.json,initial_metrics.json,history.json,gradient_history.json,
  five_epoch_report.json,console.log,complete.json.
Common: experiment_results/hint_stage_encoder/TAG/preparation/.
Weights: experiment_checkpoints/TAG-ARM/{best-macro-*.ckpt,last.ckpt}.
CSV: experiment_logs/TAG-ARM/version_0/metrics.csv.
Public test+PNG: bash scripts/evaluate_hint_stage_encoder.sh --ckpt ACTUAL.ckpt
Default full LOL15/BSD68sigma25-68/Rain100L100. For all five, add
--tasks enhance denoise derain dehaze deblur --tile-size 256 --tile-overlap 32
--tile-tasks deblur, using matched full611 GoPro evaluation.

Interpretation order
--------------------
Separate remaining migration damage from training gain. Compare current-only
and collaborative at equal updates and initial function; check that removing
history affects the claimed gain. Improving over the source alone cannot
isolate history from the shared new encoder and backbone adaptation.
Check background structure AND rain/noise residue, then all five public tasks.
If history does not beat current-only, do not claim cross-layer collaboration
or keep increasing depth/epochs as a substitute for evidence.

Verification2026-12-10
---------------------
17 local tests passed: group layout/inverse permutation, flat-input-safe
sample ranking, all active gradients, opening zero history readouts, exact
current-only counterfactual, per-sample/per-forward isolation, checkpointed
versus eager outputs/gradients, paired full-model initialization, source tensor
preservation outside encoder, native arm validation, student-chain fitting
scope, recipe/resume/registry, CPU-preparation->CUDA regression and synthetic
five-input GPU paired-audit execution. No real dataset was trained in tests.
Default-width model on synthetic32x40: FP32 paired error0, BF16 full backward
finite, all4+6+6 blocks present. Total29,293,109 parameters;29,250,011 active;
encoder3,861,172; new collaboration group290,752. These are NOT net additions.
Shell syntax and all entry-point help imports passed. No real pretrained AFEM
source is present locally at default locations, so native pretrained full-
carrier loading/fitting and RTX4090 batch8 memory/speed remain unverified.
No formal training, real-data fitting or server synchronization was performed.
