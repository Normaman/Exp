Directional Band Recovery -- DAWN-inspired, experimental (NOT a proven gain)

Reference / attribution
  DAWN: Direction-aware Attention Wavelet Network for Image Deraining,
  ACM Multimedia2023, Kui Jiang et al., DOI10.1145/3581783.3611697.
  Official code inspected at commit81f074405d594a3fdafd32f109537d06f3afaf19:
  https://github.com/kuijiang94/DAWN/blob/81f074405d594a3fdafd32f109537d06f3afaf19/DAWN/DAWN.py
  DAB/ORSNet use shared features, directional projection/subtraction and
  direct subband reconstruction. This is NOT DAWN or DAWN+ reproduction.
  DAWN+ full details/code were NOT available for a verified reproduction.
  Our adaptation uses feature tensors at three AdaIR scales, two local units
  per path, LayerNorm/no BatchNorm and final RGB L1 ONLY. The official DAWN
  training also uses Charbonnier/edge/SSIM losses; we do not import that bundle.

Scope / what disappears
  Start from AFEM-best26 carrier, NOT the current failed local-offset weights.
  Replace complete fre1/fre2/fre3: raw-RGB FFT/band mask, front guide CA,
  original FreRefine and tail channel_cross_agg are removed from the graph
  AND state_dict. Only para1/para2 and a linear projection initialization are
  transferred inside Fre. Original FreRefine.proj weights initialize NEW
  output projection; the old FreRefine computation is not retained.
  Outside Fre, original source tensors stay bitwise: Star-L2 encoder, latent,
  bottleneck RFEM+AFEM, decoder/TKSA, skips, refinement and RGB output.
  Thus soft FFT bands INSIDE the replaced Fre no longer exist. This is
  intentional whole-operator replacement, not retaining the complete best
  soft-band model and adding another branch. No clean input/task ID at inference.

New restoration operator (at all three Fre positions)
  Current feature -> signed orthonormal Haar -> LL / LH / HL / HH, all FULL C.
  Four bands -> shared C-channel context; two directional bands -> own C paths.
  Two sequential update units:
    shared context -> local residual processing
    directional mode: axis-pool shared context -> coordinate gates -> shared
      directional CONTENT; subtract from own directional feature.
    plain mode: SAME projector tensors, no axis pooling, own directional
      feature as input; ordinary local/self update (addition).
  Shared path predicts LL/HH corrections; directional paths directly predict
  reconstructed LH/HL. Inverse Haar -> linear output -> original gain interface
    S_out = para1 * output(reconstructed_features) + para2 * S.
  No trainable extra zero gamma, offset, QK matrix, low/high multiplicative
  cross-gate, restoration expert or auxiliary RGB head is introduced.
  Signed coefficients retained; no abs after inverse transform. Odd feature
  sizes replicate-pad once for analysis and crop exactly after synthesis.
  Axis names mean the varying coordinate; LH/HL edge-name conventions differ.

First comparison
  plain: local/self subband restoration control (includes pointwise gates).
  directional: shared directional projection/subtraction restoration.
  Both34,048,023total AND active parameters at default AdaIR dimensions.
  Three replacement Fre modules7,712,240parameters; source carrier29,018,329
  parameters. Net increase5,029,694, NOT7.7M. The comparison with source alone
  therefore confounds added capacity; plain-vs-directional is the main test.
  Exact matching trainable tensor shapes/common random initialization, BUT
  different function/FLOPs. This first contrast tests a bundle: source of
  projected information + pooling + subtraction. It does not separately prove
  each component; further ablations are justified only if this bundle helps.
  No original-AdaIR continuation arm: previous same-budget results exist.

Migration and initialization damage
  <=512 full-Fre teacher-forced feature-fitting updates PER arm by default.
  Same source, sampled draw seeds, effective batch and upper bound; each arm
  selects its own best equal-task normalized feature L1 on10 fixed training-
  side holdout probes (two/family), including update0. NO public tests used.
  Freeze every outside-Fre tensor AND original para1/para2 during fitting.
  Fit only replacement cores/linear outputs. No permanent teacher or bypass.
  Fresh AdamW for formal training. No fitted optimizer state is reused.
  Different arms may select different fit steps/functions: no claim of equal
  initial RGB output, exact pretrained transfer, or assured PSNR recovery.
  Full370-crop FP32 BEFORE formal training records per-task PSNR/SSIM and
  protected-structure/affected-region/flat-region error proxies. Numerical
  safety gate only (unclamped finite/amplitude), not endless fitting until
  every task returns to source. Large initial damage must be reviewed as such.
  --prepare-only: bounded migration plus full RGB audit, no formal training.
  Completed preparation is reused. Interrupted preparation is NOT silently
  reset: choose a new tag; existing report/weights stay intact.

Formal recipe (both arms independently)
  Reduced data; fixed grouped10% training-side holdout; five equal families,
  denoise sigma25 ONLY. 3072 replacement draws/epoch (not full traversal).
  Patch192; local batch2 x accumulate4; server batch8 x accumulate1.
  384AdamW updates/epoch;30 NEW epochs EACH,60 total arm-epochs for both.
  Constant LR backbone5e-6 / retained1e-5 / new recovery5e-5; L1 only.
  All active backbone unfrozen; bf16 training, FP32 validation, no TF32.
  Best-macro + last only. Every5 epochs informational trends/interventions;
  no automatic LR decay or early stop. Native resume includes optimizer
  moments/counters/LRs/global_step and epoch-primed sampling. An interrupted
  unsaved partial epoch is replayed from last COMPLETED epoch, not minibatch.

User commands (NO TRAINING STARTED BY IMPLEMENTATION)
  Local:
    bash scripts/run_directional_band_recovery.sh --dry-run
    bash scripts/run_directional_band_recovery.sh --prepare-only
    bash scripts/run_directional_band_recovery.sh
  Server after syncing these NEW files:
    cd /root/Exp
    bash scripts/run_directional_band_recovery_server.sh --dry-run
    bash scripts/run_directional_band_recovery_server.sh
  Proposal only: append --arms directional
  Resume a trained arm: append --arms directional --resume
  Epoch budget: --epochs 30 means30 per arm, not30 total across two arms.
  Pass --init-ckpt to a full native bottleneck RFEM+AFEM checkpoint if the
  default export ckpt/cross-band-kernel-source-afem-best26.pt is absent.
  No fallback to official AdaIR or unrelated trained replacement is allowed.
  Current source export may exist only on SERVER: local synthetic tests do
  NOT imply a real-source load/data audit/GPU speed or memory test succeeded.
  Interactive foreground TQDM + console.log; no nohup/pipes; launcher refuses
  occupied GPU and never stops current training. No server automatically synced.

Evaluation (whole images, save PNGs)
  bash scripts/evaluate_directional_band_recovery.sh --ckpt PATH
  Default: full LOL15, BSD68sigma25-68, Rain100L100; seed0, FP32, saved images.
  Add --tasks enhance denoise derain dehaze for full four tasks.
  Full GoPro611 also: --tasks enhance denoise derain dehaze deblur
    --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1
  Match source test padding/tiling/noise protocol; no GT-mean brightness fix.
  The evaluator rejects migration-only weights and wrong arm/version/code.

Interventions (append --intervention MODE [--levels 1 2 3])
  no_compensation: remove cross-direction subtraction (plain: own update).
  unpooled_compensation: directional shared input retained, remove axis pool.
  mean_compensation / shuffle_compensation: destroy locality/alignment.
  identity_restorer: only bypass subband core, retain output/gain interface.
  bypass_fre: whole block returns S; NOT equivalent to identity_restorer.
  Every5 epochs probes10rain+10noise crops; no/random perturbations are
  sensitivity tests, NOT replacements for trained ablations.

Records: experiment_results/directional_band_recovery/TAG/ARM/
  configuration.json: immutable source/list/code hashes and full recipe.
  preparation/report.json + prepared.pt: bounded migration, chosen step.
  prepared_rgb_audit.json: full initial audit for --prepare-only.
  initial_metrics.json / initial_scale_audit.json: before first formal update.
  history.json / gradient_history.json / five_epoch_report.json / console.log.
  Checkpoints: experiment_checkpoints/TAG-ARM/best-macro-*.ckpt and last.ckpt.

Acceptance / limits
  First compare directional vs plain after accounting for different initial
  damage, then source/previous continuation. Require rain/noise improvement,
  less protected-structure damage AND no extra degradation residue. Inspect
  full test images24/74; crop proxies alone do not prove semantic protection.
  Direction agreement is not a rain label; coordinate pooling is still
  axis-aggregated rather than unrestricted position-specific reasoning.
  Removing a new operation should produce a meaningful final-output effect;
  that alone still does not prove the effect is beneficial.
  No novelty/PSNR improvement guaranteed by transplanting DAWN's mechanism.
