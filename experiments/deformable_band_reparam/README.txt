Deformable-band neighbor-gradient reparameterization (paired pilot)

WHAT CHANGES / WHAT DOES NOT
  ALL THREE FreRefine scales use the new parameterization, not one TKSA.
  Keep the trained original SpatialGate/ChannelGate/projection as CENTER
  priors; FFT guide, front/tail channel CAs, soft bands, TKSA, Star encoder,
  bottleneck RFEM+AFEM, decoder and RGB output interfaces are unchanged.
  Old experiments/deformable_band_fre and its checkpoints are NOT edited.
  No candidate-matching encoder, auxiliary loss, teacher, clean-image input,
  task label at inference, learned residual gamma or functional fitting.
  This is a trainability experiment, NOT yet a new proven restoration method.

PRECISE OPERATOR (PER BAND; THEN ADD L/H AND USE ORIGINAL PROJECTION)
  U = sum_j [g(p)*1(j=center)+a_j(p)] V(p+r_j+d_j(p))
      + m sum_j q_j(p) [V(p+r_j+d_j(p))-V(p+r_j)].
  g is the trained original center gate; a=tanh(coefficient logits) is signed,
  NOT a probability. d=4*tanh(offset logits) in FEATURE pixels. Same S/L/H
  context encoder, nine3x3 anchors, four CHANNEL groups, same seeds as V1.
  q is uniform over valid NONCENTER integer anchors at each pixel. It sums
  to1 where a valid neighbor exists, otherwise0 (e.g.1x1). No duplicate
  padded anchors receive q, although learned V1 terms still replicate borders.
  m=0: coupled control, EXACT same V1 deformable function/parameter gradients.
  m=1: decoupled proposal; fixed q gives noncenter offsets a nonzero Jacobian
    even before a learns. Both center-offset pathways are unchanged.
  Initial a=0,d=0: each sampled difference is exactly zero, preserving the
  source output. Fixed-reference VALUES remain differentiable, so unwanted
  feature Jacobians also cancel at initialization. Reference COORDINATES
  must stay fixed; moving both terms would defeat this experiment.
  The q correction is algebraically another term in the same sampled-value
  operator, not a new RGB/encoder branch or a learned recovery expert.
  This preserves the original center mechanism; do NOT claim it is removed.

WHY / LIMITATIONS
  V1: derivative of a_j*V(p+r_j+d_j) with respect to noncenter d_j contains
  a_j. With a_j=0 those offsets start blocked (center offsets are NOT blocked).
  This experiment removes that particular coupling without randomizing a_j
  and damaging the pretrained model's starting output. It does NOT prove
  that small offsets were the sole cause of previous results. No penalty
  forces offsets large: magnitude is not a restoration quality criterion.
  Context parameters still start with zero first gradient because BOTH
  readout heads are zero; their gradients activate after head updates.
  Nonzero first offset gradients require nonflat useful input/feature slopes;
  they are verified on synthetic inputs, not guaranteed at every real pixel.
  Learned geometry may follow rain as well as real texture. No semantic
  reliability/clean-reference interpretation follows from this operator.

PAIRED DESIGN / DEFAULT
  Default ONLY decoupled,10 new epochs; do not automatically rerun the old
  control. The existing V1 deformable10-epoch result is a historical control.
  Optional --arms coupled decoupled runs a fresh strictly paired experiment.
  Both arms have SAME serialized/trainable parameter counts, initialization,
  active offset heads, fixed-reference reads, draws, update budget and LRs;
  reference mass0 vs1 is the only forward/learning change. Equal operation
  structure does not promise identical measured runtime or bitwise GPU runs.
  Re-run neither original AdaIR nor the already-completed continuation here.
  Do NOT initialize from V1's trained last/best when comparing to its fresh
  10-epoch result: source must be AFEM-best26 in both. No old optimizer import.

TRAINING RECIPE
  Same AFEM-best26 export (server ckpt/cross-band-kernel-source-afem-best26.pt)
  or local native best-balanced-025-0.2854.ckpt fallback. Strict source load.
  Reduced dataset, equal five families, noise sigma25 only, seed20261013.
  3072 replacement draws/epoch; effective batch8;384updates/epoch;3840/10epochs.
  Replacement draws are NOT guaranteed full-image traversal.
  Local batch2/accumulate4/workers2; server batch8/accumulate1/workers8;
  patch192, BF16 training, FP32 validation, final L1 only, AdamW weight decay.01.
  ALL ACTIVE backbone unfrozen. Constant backbone5e-6/retained1e-5/new5e-5;
  no scheduler, automatic early stop or automatic tuning.
  Same grouped10% reduced-train holdout:370 fixed crops, NOT public test.
  Prior official pretraining may have seen holdout scenes. Public test must
  remain separate; do not report these crop metrics as paper test numbers.
  Full pre-update raw RGB equivalence gate<=1e-6 BEFORE any optimizer update.
  The gate fails directly; it does NOT launch fitting until it passes.
  New code/source/list hashes pinned; do not edit active jobs. Resume only
  native same-recipe completed-epoch last.ckpt with optimizer/sampling state.

COMMANDS (USER STARTS; NO AUTOMATIC TRAINING OR SERVER SYNC)
  Local proposal:
    bash scripts/run_deformable_band_reparam.sh
  Server proposal (after syncing these new files and the unchanged dependency):
    cd /root/Exp
    bash scripts/run_deformable_band_reparam_server.sh
  Optional paired fresh control+proposal:
    bash scripts/run_deformable_band_reparam_server.sh --arms coupled decoupled
  Preview: append --dry-run (no formal jobs/result files created).
  Initial full370 inference-only audit: append --audit-only.
  Native resume: append --arms decoupled --resume.
  Choose epochs/batch BEFORE first launch under a fresh tag; no silent changes
  to pinned runs. Batch4/accumulate2 is available if8 does not fit. Added
  fixed-coordinate reference uses one integer gather (not four bilinear
  reads), but full batch8/patch192 GPU speed/VRAM is NOT benchmarked here.
  Foreground progress+console.log. Busy-GPU guard never stops another job.

RECORDS AND DIAGNOSIS
  experiment_results/deformable_band_reparam/<tag>/<arm>/:
    configuration.json, console.log, initialization_load.json,
    initial_metrics.json, initial_scale_audit.json, history.json,
    gradient_history.json, five_epoch_report.json, complete.json.
  experiment_checkpoints/<tag>-<arm>/: best-macro-*.ckpt and last.ckpt.
  experiment_logs/<tag>-<arm>/version_0/metrics.csv.
  phase_epoch is1-based; checkpoint epoch filename is0-based.
  Every epoch first backward reports offset/coefficient weight AND bias
  center vs noncenter gradient norms PER SCALE. Finite gradients alone do
  not prove useful recovery. No automatic stop based on one norm value.
  Every5epochs: mean of last5 vs prior5, per-task PSNR/SSIM and source-fixed
  rain/noise structure/affected/flat error proxies. Proxies are not semantic GT.
  Sample10rain+10noise crops for center_only, zero_coefficients,
  no_condition, shuffle_condition, zero_offsets, mean_offsets, shuffle_offsets;
  decoupled also no_reparam. No learning occurs in these inference probes.
  no_reparam removes ONLY q correction at CURRENT weights; NOT a separately
    trained coupled baseline and NOT the original AFEM output.
  zero_offsets removes coordinate motion: q correction=0, signed coefficient
    aggregation remains on fixed anchors. Not an independently trained arm.
  zero_coefficients leaves q correction AND center-offset pathway active;
    it does NOT turn off the whole neighbor mechanism in decoupled.
  center_only zeroes coefficients AND offsets; current trained original gates
    and projection remain. Backbone/retained weight updates are not undone.
  Other condition/offset probes retain exactly V1 meanings. All interventions
  are sensitivity evidence, NOT trained-ablation proof of improvements.

PUBLIC TEST (FULL LOL15/BSD68 SIGMA25-68/RAIN100L100; SAVE PNGS)
  bash scripts/evaluate_deformable_band_reparam.sh --ckpt PATH
  Four tasks: append --tasks enhance denoise derain dehaze.
  Five including all611GoPro: --tasks enhance denoise derain dehaze deblur
    --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1.
  Match source protocol. --intervention MODE --levels 1 2 3 is supported.
  Native source/arm/version/code hashes are checked; old V1 weights are not
  silently loaded as a new native run. Tests use temporary synthetic weights.

DECISION RULE
  First confirm noncenter gradients and geometry dependence actually grow.
  Then require restoration/structure improvements without extra rain/noise
  residual and without sacrificing other tasks. Contributions must survive
  a trained comparison and public test, not merely offset/feature pictures.
  If geometry becomes influential but not helpful, consider candidate
  compatibility next, not more epochs or a force-large-offset regularizer.
  No code/test success is reported as PSNR gain or sufficient paper novelty.

LOCAL VERIFICATION COMPLETED
  26 new tests;97 combined tests passed (including V1/channel/OCA/AFEM).
  Exact initial source function on tiny/odd/1x1/1xN/Nx1, FP32 and CPU BF16;
  source feature Jacobian preserved; all noncenter anchors can receive offset
  gradient at zero coefficients; coupled remains V1-identical at nonzero
  fields in both output and parameter gradients; no image/group leakage;
  chunk recomputation gradients; native arm/mass guards; synthetic Lightning
  initialization, first-gradient records, five-epoch interventions and resume
  contracts. Temporary CPU random fixtures are NOT real-data training.
  Real local native AFEM-best26 source strictly loaded into full-size models:
  BOTH arms raw maximum output error0 on random32x40,128x128 and192x192.
  Full native-source synthetic first backward: coupled noncenter offset-head
  weight gradients0 at all scales; decoupled norms approximately9.08e-5,
  7.04e-4,1.14e-3. These are examples on random inputs, not restoration gains.
  Both arms29,162,169 total /29,119,071 active parameters;143,840 new sampling
  parameters (same as V1 deformable). No added learnable parameters in this
  reparameterization. Shell syntax, launch dry-run and evaluator help passed.
  No actual fitting/training, public test, full370 initial audit or GPU speed
  benchmark was launched. No server sync was performed by these checks.
