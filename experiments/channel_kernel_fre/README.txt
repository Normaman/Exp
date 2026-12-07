Channel-Kernel Fre: grouped spatial restoration + current-feature channel mixing

Scope: three COMPLETE Fre replacements, not a decoder/backbone replacement.
  Keep AFEM-best26 source encoder/Star-L2, latent, bottleneck RFEM+AFEM,
  decoder/TKSA, skips, refinement, output RGB residual.
  Remove original RGB Fourier split, front guide CAs and FreRefine.
  Reuse old tail CA's projection WEIGHTS, not its old two-input computation.
  No expert, task label, extra RGB restoration branch, teacher at inference.

New Fre (each of fre1/fre2/fre3)
  S -> copied tail V 1x1 + V depthwise3x3 -> value V
  S -> LN(S) + raw channel mean/std -> 1x1 + GELU + residual depthwise3x3
    -> four signed7x7 kernel fields, two frequency gains per field
    -> FFT/IFFT on KERNELS (not image low/high separation)
  V -> four-group local kernel aggregation -> U
  S -> copied Q/K projections + depthwise3x3 -> channel matrix A(S)
  U -> A(S) @ U -> copied output projection -> original para1/para2 interface.
  Q/K describe CURRENT features, not a certified clean structure descriptor.
  All groups execute, no expert selection. Spatial kernels do not mix values
  between groups; dense value/readout projections and A mix channel features.

Training arms
  local: same contextual kernel generator, effective fields tied/shared across
    all channels, NO dynamic channel matrix. V/readout still mix channels.
  channel: same shared effective kernel, PLUS A(S) @ U.
  grouped: independent four-group effective kernels, same A(S) @ U.
  grouped_flat (optional): grouped, but average the two frequency gains.
  Default queue local/channel/grouped, 30 NEW formal epochs EACH (90 total).

What can be attributed
  channel vs grouped: identical parameter count, copied source tensors,
    shared prepared weights and exact initial function; grouping is different.
    Shared arm still computes four candidate fields then ties them, so equal
    parameter count does NOT mean equal effective function capacity.
  local vs channel: adding the mixer changes capacity AND the graph; both fit
    to the same source with equal limits but separate initial functions.
    It is a structural/capacity diagnostic, NOT a parameter-matched proof
    that dynamic relations alone account for improvement. Add a matched
    static/capacity control if this contrast becomes a claimed contribution.
  Neighborhood conditioning is present in ALL arms; it is not isolated by
    these comparisons. no_context inference is only a sensitivity probe.
  grouped vs grouped_flat can isolate frequency selectivity in trained arms;
    there is no presumption frequency modulation must be useful.
  This is an evidence-driven mechanism pilot, NOT already a paper innovation.

Migration (no existing weights/results changed)
  Source: successful AFEM-best26 carrier, NOT the failed Fre replacement or
    latest visual-condition experiment. Outside-Fre tensors retained bitwise.
  Fre para1/para2, tail V/project_out, and Q/K/temperature (where present)
    are copied. Current K source and V processing differ from original Fre,
    so copied weights do NOT guarantee source-output equivalence.
  Bounded functional fit <=512 optimizer updates per FAMILY:
    preparation/local: local graph, own fit.
    preparation/channel: channel graph, shared by channel/grouped/grouped_flat.
  Fit neutral gains, force shared kernels, tie group parameters after each
    step. Freeze all non-Fre tensors and Fre output scales. Ten fixed train-
    side holdout probes select best feature fit; no public test selection.
  Grouped starts with identical fields then can specialize immediately via
    different value-group gradients. No extra zero output or residual gamma.
  Fresh formal optimizer. Full370 initial FP32 validation exposes migration
    damage, with raw-amplitude safety but NO all-task-full-recovery gate.
  Interrupted fitting is not silently rerun; choose a fresh tag to restart.

Recipe
  Reduced dataset; five equal task families; noise sigma25 only.
  3072 replacement draws/epoch, not a guaranteed full traversal.
  10% grouped training-side holdout370 fixed crops, NOT the public test set.
  patch192; server batch8 x accumulation1; local batch2 x accumulation4.
  384 formal optimizer updates/epoch;11520/arm at30 epochs.
  All ACTIVE carrier weights unfrozen; final L1 only, AdamW .9/.999 wd.01.
  CONSTANT LR backbone5e-6, retained adapters/projections/scales1e-5,
    new kernel/context parameters5e-5. Fit LR2e-4, no weight decay.
  No automatic LR decay or early stopping. Every5 epochs compare windows.
  Foreground TQDM + console.log, metrics CSV, history, gradient history.
  Compact best-macro+last checkpoints, no per-task checkpoints.
  Hash-pinned code/source/data lists; exact native completed-epoch resume.

Commands (YOU start, no automatic training)
  Server all3: bash scripts/run_channel_kernel_fre_server.sh
  Only full proposal: append --arms grouped
  Matched main comparison only: append --arms channel grouped
  Optional spectral control: append --arms grouped grouped_flat
  Preview (no files/training): append --dry-run
  Fit+full initial audit, NO formal training: append --prepare-only
  Native resume one arm: append --arms grouped --resume
  Local: bash scripts/run_channel_kernel_fre.sh
  Evaluate: bash scripts/evaluate_channel_kernel_fre.sh --ckpt PATH
    default full LOL15/noise25-68/Rain100L100; seed0, FP32, PNG output.
    Add --tasks enhance denoise derain dehaze for full four tasks.
    Full GoPro611: add deblur and --tile-size 256 --tile-overlap 32
      --tile-tasks deblur --tile-batch-size 1. Match source tiling protocol.

Inference interventions: --intervention MODE [--levels 1 2 3]
  identity_kernel: skip spatial kernel correction, keep projections/mixer.
  flat_groups: remove between-frequency-group selectivity (not channel groups).
  tie_groups: share effective kernel across CHANNEL groups, keep other parts.
  mean_kernel / shuffle_kernel: remove/change spatial alignment within image.
  no_context: remove learned3x3 condition update (still current S context).
  identity_attention / uniform_attention / shuffle_attention: intervene on
    channel matrix, NOT spatial token matching or semantic rain selection.
  bypass_fre: replace entire new Fre by S (source equivalence NOT implied).
  Every5 epochs probes10 rain+10 noise crops; record altered-native PSNR/RMS
    and protected-structure/affected/flat errors. Probes are sensitivity clues,
    not trained ablations, and off/mean improvements can trade off structure.

Acceptance
  Compare same-epoch, recent5 averages and full initial damage, not lucky best.
  Grouping should improve rain/noise vs channel with reduced structural error,
    without sacrificing haze/low-light; then check public full images.
  Count functional recovery separately from net improvement over AFEM source.
  Do not infer texture/rain discrimination just from kernel/gain visualizations.
  If grouping remains unused or only recovers migration damage, do not extend
    indefinitely or call this structure protection without paired evidence.
