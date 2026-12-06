AFEM-style full-Fre replacement pilot (not official AdaptIR reproduction)

Scope
  Replace ALL of fre1/fre2/fre3, not an extra condition map or parallel branch.
  Current S -> dense 1x1 value -> per-position 7x7 kernel restoration
            -> dense 1x1 readout -> original para1/para2 output interface.
  Delete original RGB FFT split, both guide CAs, FreRefine and tail CA.
  Keep source encoder, Star L2, latent, bottleneck RFEM+AFEM, all decoder
  blocks including trained TKSA, skip connections, refinement, RGB residual.
  Direct RGB guide argument is deliberately unused; input-only blind inference.

Paired arms
  dynamic: SAME parameters, SAME local signed kernels and two gain outputs;
           average gains so response has no between-frequency-group difference.
  spectral: separate inner/outer radial gain groups on each 7x7 KERNEL FFT.
  Frequency grouping is still used for KERNELS, not for classifying image
  texture/noise. Both share each position's kernel across feature channels.
  No explicit spatial reference retrieval, texture/rain semantic separation,
  confidence map, experts, extra RGB output or frequency loss.
  This is a mechanism-transfer control experiment, not a new AFEM invention.

Relation to previous failures
  stage_adaptir also replaced many decoder MDTA blocks and passed band
  conditions across stages. Here ONLY Fre changes, with no new decoder path.
  adaptive_kernel already implements the base kernel idea; this study does
  not claim the operator itself is new. It tests full-Fre placement on the
  successful AFEM carrier under a controlled, paired migration.

Initialization and fitting
  Default source: cross-band-kernel-source-afem-best26.pt, fallback native
  bottleneck-AFEM best26 checkpoint. NOT local-visual-guidance weights.
  Non-Fre source tensors and original para1/para2 scales retained bitwise.
  Identity new kernels do NOT preserve the removed pretrained Fre function.
  Once per tag, fit dynamic kernels/value/readout <=512 optimizer updates;
  gains kept exactly neutral, other source tensors and scales frozen.
  Equal-task normalized full-Fre I/O loss; training inputs only, no GT loss.
  Ten fixed training-side holdout crops select bounded best feature fit.
  BOTH arms load the SAME fitted parameters (only arm marker differs), so
  their initial function is identical. Then fresh formal optimizers.
  No permanent teacher/bypass; no unlimited fitting, no requirement that
  every task fully recover. Full370-crop initial FP32 metrics report damage.
  Numerical raw-amplitude safety failures still stop before optimization.
  Fitting is migration assistance, NOT the research contribution.

Defaults
  30 formal epochs EACH, dynamic then spectral (60 arm-epochs total).
  3072 replacement draws/epoch, five equiprobable task families, sigma25 only;
  reduced train data, 10% grouped holdout370 fixed crops, NOT public test.
  patch192; server batch8 x accumulation1; local batch2 x accumulation4.
  Effective batch8:384 updates/epoch;11520/arm. No batch32 shortcut.
  All ACTIVE carrier weights unfrozen; L1 only; AdamW .9/.999, wd.01.
  Constant LR backbone5e-6 / retained adapters1e-5 / new Fre5e-5.
  No automatic LR decay/early stopping; every5-epoch reports only.
  Console TQDM + console.log, history.json, five_epoch_report.json, CSV.
  Best-macro+last checkpoints ONLY. Recipe/code/source/data-list hash checks.
  Native resume from completed epoch preserves optimizer and sampler state.
  Interrupted shared fitting is NOT silently restarted; use a new tag.

Commands (run YOURSELF, nothing automatically starts)
  Local: bash scripts/run_afem_fre_replace.sh
  Server: bash scripts/run_afem_fre_replace_server.sh
  Proposal only: append --arms spectral
  Dry run: append --dry-run (read-only, no configuration/weights created)
  Fit + full initial audit only: append --prepare-only
  Resume one arm: append --arms spectral --resume (exact original recipe)
  Evaluate: bash scripts/evaluate_afem_fre_replace.sh --ckpt PATH
  Default evaluation: full LOL15/BSD68 sigma25/Rain100L100, seed0, save images.
  All five incl FULL GoPro611: append --tasks enhance denoise derain dehaze deblur
    --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1
  Use identical tiling/protocol for source comparison; not interchangeable
  with un-tiled scores. Test images24/74 are diagnostics, not fitting targets.

Interventions, every5 epochs on10 rain+10 noise validation crops
  identity_kernel: remove new kernel correction, keep value/readout/scales.
  flat_groups: average gains; remove frequency selectivity, NOT spatiality.
  mean_kernel: replace kernel field with per-image spatial mean.
  shuffle_kernel: roll complete kernel fields INSIDE each image, not batch.
  Public evaluator also supports --levels 1/2/3 and bypass_fre.
  Altered-native PSNR, output RMS, protected-structure gradient error and
  affected/flat-region errors logged. Interventions are sensitivity probes,
  NOT trained ablations; large dependency does not imply net improvement.

Acceptance
  Compare paired SAME-epoch and recent5 averages, not only each lucky best.
  Spectral should outperform dynamic on rain/noise and structural errors
  without trading away haze/low-light. Require actual spatial intervention
  sensitivity consistent with improved structure, then public full images.
  If both merely recover migration damage or neither uses the local kernel
  effectively, do not extend indefinitely or claim new structure protection.
