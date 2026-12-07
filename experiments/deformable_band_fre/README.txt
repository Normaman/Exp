Source-compatible deformable cross-band value aggregation (pilot, NOT proven)

PURPOSE AND HONEST SCOPE
  Generalize ALL THREE FreRefine operators, not whole Fre or one TKSA.
  Keep trained soft FFT, both guide CAs, tail channel CA, para1/para2,
  Star-L2 encoder, latent, bottleneck RFEM+AFEM, decoder/TKSA and RGB residual.
  Unlike full-Fre resets, ALL original source tensors keep their keys/values.
  The original SpatialGate, ChannelGate and projection are deliberately kept:
  they generate CENTER priors of the new generalized operator. They are NOT
  claimed deleted, replaced by clean semantic masks, or a standalone bypass.

ONE UNIFIED OPERATOR
  At each position p, band b and channel c:
    U_c(p) = sum_{b,j} [old_center_prior_{b,c}(p)*1(j=center)
                        + delta_a_{b,group(c),j}(p)]
                       * band_{b,c}(p+r_j+offset_{b,group(c),j}(p))
    output = original_projection(U)
  low-band prior = original SpatialGate(high); high-band prior = original
  ChannelGate(low). Values are the ORIGINAL L/H features, not new RGB outputs.
  S/L/H -> channel LN ->1x1/GELU/depthwise3x3/GELU -> coefficient/offset heads.
  Four CHANNEL groups, not experts; nine3x3 sampling anchors per band.
  Signed coefficient deltas=tanh(logits); offsets=4*tanh(logits) in FEATURE
  pixels. Coefficients are not probabilities or confidence labels.
  With all new fields ZERO, only center samples contribute, giving exactly
  the original FreRefine mathematics. No tiny gamma, output-zero restorer,
  original-module base_fusion, auxiliary loss, teacher fitting or distillation.
  The mathematical sum contains the old center contribution as a special
  case; this functional expansion alone is NOT a paper innovation.

SAMPLING / INITIALIZATION
  Native PyTorch bilinear gather in pixel coordinates, border replication;
  no grid_sample normalized-coordinate roundoff and no custom CUDA build.
  Integer coordinates read exact values. At interpolation kinks a one-sided
  cell derivative is used. Sampling and accumulation run FP32; each band is
  cast back before L+H to preserve original autocast product rounding.
  Row chunks8 and recomputation bound activation memory. Chunk/batch/group
  independence and derivatives must be checked; GPU gather backprop is not
  claimed bitwise deterministic across runs.
  Both new readout heads start zero; MAIN old-center value aggregation is
  nonzero. On ordinary nonflat inputs, coefficient heads and center-offset
  heads can receive gradients on the FIRST backward. Context gradients start
  zero and activate after head updates; off-center offset gradients initially
  zero until corresponding coefficients learn. No claim all offsets are
  immediately effective or every parameter has a nonzero first gradient.
  Fresh condition-encoder RNG seed matches across arms. All trained source
  tensors, including center gates/P, retained bitwise at construction.
  Full370 FP32 pre-update audit compares RAW outputs against the same source.
  Max error >1e-6 fails BEFORE formal training, not an endless fit gate.

TWO ARMS
  fixed: same adaptive coefficients, fixed anchor locations; offset head
    serialized but frozen/unused. Does NOT mean a fixed convolution kernel.
  deformable: identical topology/initial function, learnable sampling offsets.
  Same source, data draws, effective batch, constant LRs, formal updates.
  Equal stored parameter count, NOT equal trainable count/FLOPs: report the
  extra active offset head. No original-model continuation arm (already done).
  Learned offsets do NOT prove samples are clean or structure-preserving;
  rain can also be directional, repetitive and selected by deformable sampling.

VERIFICATION COMPLETED LOCALLY
  18 new tests /71 combined regression tests passed, including finite active
  gradients, source-function initialization under FP32/CPU BF16, exact integer
  samples, fractional sampling+derivatives against grid_sample, borders,
  no cross-image/group value leakage, checkpointed chunk equivalence,
  intervention sensitivity, tiny synthetic Lightning reports/resume contracts.
  Real native AFEM-best26 source strictly loaded into full-size models.
  Random CPU32x40,128x128,192x192 forward: maximum raw-output error0 for BOTH
  arms against source; all original source tensors unchanged.
  Serialized parameters29,162,169 (~29.16M), added143,840.
  Active fixed29,099,055 / deformable29,119,071 (20,016 offset-head difference).
  These are implementation checks, NOT restoration/structure improvement.
  No real-data fitting/training, full370-image audit or GPU performance
  benchmark was automatically started. No trained project weights generated.

PRIMARY REFERENCE / DIFFERENCE FROM PREVIOUS WORK
  SADT (CVPR2025): A Universal Scale-Adaptive Deformable Transformer for Image
  Restoration across Diverse Artifacts. Scale-enhanced deformable convolution
  and scale-adaptive deformable attention motivate changing sampling geometry.
  https://github.com/csxyhe/SADT
  This implementation is NOT its official SADA/SEDC, network or reproduction.
  Previous KBA/AFEM-style local kernels reweight fixed locations; CSA/OCA use
  fixed windows; lifting changes coordinates in feature/band space. Here the
  actual SPATIAL sample coordinates move. This difference is an experimental
  hypothesis, NOT proof of novelty; deformable sampling itself is established.

RECIPE / REPORTS
  AFEM-best26 source export/fallback, NOT failed replacement/OCA weights.
  Reduced data, five equal families, sigma25 only, split seed20261013.
  3072 replacement draws/epoch (NOT guaranteed full traversal), patch192.
  Fixed grouped10% train-side holdout370 crops (100noise/20rain/162haze/40blur/
  48low), NOT public test. Prior official pretraining may have seen these scenes.
  Local2xaccumulate4; server8x1; effective batch8,384updates/epoch.
  Default10 NEW formal epochs EACH (20 total arm-epochs),3840updates/arm;
  short pilot, not a claim of full convergence. --epochs can change BEFORE
  launching a new tag; exact native resume does not silently alter the recipe.
  All ACTIVE backbone unfrozen; constant backbone5e-6, retained1e-5,new5e-5.
  L1 only, AdamW .9/.999 eps1e-8 wd.01, BF16 training, FP32 validation.
  No fitting, FFT/gradient/segmentation losses or task labels at inference.
  Five-epoch trend reports ONLY, no automatic LR decay/early stop. Compact
  best-macro+last checkpoints. Foreground TQDM+console.log, CSV, history.json,
  source-region errors, new-field/gradient diagnostics, code/data/source hashes.
  Resume from completed epoch restores optimizer and epoch-addressable draws.

COMMANDS (USER STARTS; NO AUTOMATIC TRAINING)
  Local: bash scripts/run_deformable_band_fre.sh
  Server: bash scripts/run_deformable_band_fre_server.sh
  Preview without writes: append --dry-run
  Full initial370-crop identity audit ONLY: append --audit-only
  Only proposal: append --arms deformable
  Native same-recipe resume: append --arms deformable --resume
  Both arms use independent fresh optimizers. Existing unrelated jobs/results
  are never stopped/overwritten. Do not launch over a busy training GPU.
  Batch8 patch192 throughput/VRAM must be benchmarked on YOUR4090; if needed
  choose batch4/accumulate2 BEFORE launch (same384updates), not mid-run edits.

TEST / INTERVENTIONS
  bash scripts/evaluate_deformable_band_fre.sh --ckpt PATH
  Full LOL15/BSD68sigma25-68/Rain100L100, FP32 seed0, save PNGs.
  Four tasks: --tasks enhance denoise derain dehaze
  Full five including611GoPro: --tasks enhance denoise derain dehaze deblur
    --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1
  Match source inference protocol. --levels 1 2 3 selects intervention scales.
  zero_offsets: exactly the fixed-grid computation at this checkpoint's
    other parameters; NOT the independently trained fixed model.
  mean_offsets / shuffle_offsets: spatial average/roll ONLY offsets within
    each image; coefficients/priors/values stay in place.
  zero_coefficients: remove new coefficient deltas, keep center offsets.
  center_only: zero BOTH new fields, use original gate/project computation
    with CURRENT trained weights, NOT undo backbone/retained-weight updates.
  no_condition: zero normalized S/L/H before context; learned biases remain.
  shuffle_condition: roll context before predicting BOTH fields; no batch mix.
  Every5 epochs10rain+10noise probes: four coefficient/condition interventions
  in fixed, plus three offset interventions in deformable. Record final PSNR,
  output RMS and source-fixed structure/affected/flat error proxies.
  These regions are not semantic truth; intervention effects are sensitivity,
  not trained-ablation proof or guarantee that background grids are protected.

ACCEPTANCE
  Require stable improvement over fixed AND source, lower structure error
  without increased degradation residue, and meaningful geometry dependence.
  Inspect multiple fixed ROIs, not only Rain24 or attention/offset pictures.
  If geometry is unused or offsets trade structure for residue, do not claim
  a clean-structure mechanism or extend training indefinitely.
