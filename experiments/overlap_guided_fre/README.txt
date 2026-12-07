Observation-guided overlapping spatial recovery (pilot, not a proven improvement)

WHAT IS REPLACED
  ALL THREE FreRefine cores, not entire Fre modules, not one TKSA block.
  Keep source FFT soft bands, both guide channel CAs, tail channel_cross_agg,
  para1/para2; keep Star-L2 encoder, latent, bottleneck RFEM+AFEM, decoder/TKSA,
  skips, refinement and RGB output residual. No expert or task label at inference.
  Old low->high global gate and high->low spatial gate are removed completely.
  Old FreRefine.proj is copied as the new core's output projection; all other
  source tensors OUTSIDE FreRefine are retained bitwise during initialization.

NEW CORE AT EACH SCALE
  Current S -> LN -> Q, base K/V (1x1 + depthwise3x3).
  guided: [L,H] -> fixed channel LN -> condition projection -> additive K/V.
  spatial: same-shaped condition projection instead takes [S,S].
  Query windows8x8; overlapping K/V neighborhoods12x12, relative position bias.
  Explicit attention between PIXEL tokens, NOT channel-token attention and
  NOT FFT multiplication labelled as pixel retrieval. Attention directly
  aggregates values. Output projection -> U -> U+GDFN(LN(U)) -> aggregate.
  Original tail channel CA(S,aggregate) -> para1*payload+para2*S.
  No separate image-dependent path bypasses spatial attention INSIDE the new
  core. The original tail CA, outer Fre skip and network skips remain, so
  dependency on the new core must still be measured rather than presumed.
  Invalid padded K/V positions are masked; arbitrary positive feature sizes
  and non-window-multiple shapes supported. Padding is cropped after attention.
  Window attention is chunked, using PyTorch SDPA; does not attend globally
  across image pixels. No batch mixing, no wraparound at image boundaries.

REFERENCES / BOUNDARIES
  X-Restormer (ECCV2024), A Comparative Study of Image Restoration Networks
  for General Backbone Network Design, alternates MDTA and HAT overlapping
  spatial attention. https://arxiv.org/abs/2310.11881
  HAT supplies the window8, overlap0.5 construction. Here the two-input K/V
  conditioning and placement INSIDE AdaIR FreRefine are adaptations, not an
  official reproduction or evidence of novelty/guaranteed restoration gains.
  https://arxiv.org/abs/2309.05239
  L/H are outputs of the original channel CAs, NOT clean image subbands or
  spatially certified structure. Their values also depend on S. This design
  does not certify rain/texture separation or repair upstream information loss.
  Related spatial cross-attention was tried before (CSA, dual spatial/frequency
  and structure matching); this is NOT claimed as a never-tried broad direction.
  It specifically preserves the trained front/tail, uses overlapping spatial
  values without a parallel base-fusion bypass, and tests guide contribution.

LOCAL VERIFICATION
  19 new tests, 53 combined with existing channel-kernel/AFEM-Fre tests passed.
  Checks include odd/tiny shapes, masked borders, exact window alignment,
  no cross-image leakage, FP32/BF16 paired equality, active gradients,
  synthetic tiny Lightning reporting/interventions/checkpoint contracts.
  Full-size native AFEM-best26 source strictly loaded; all retained tensors
  bitwise unchanged; CPU random32x40 forward finite and paired error exactly0.
  Both serialized models:31,262,815 parameters (~31.26M).
  Spatial active:29,592,607; guided active:31,219,717.
  No real-data fitting/training, no persistent trained weights generated.
  Server batch8/patch192 memory and throughput NOT benchmarked here. If OOM,
  use batch4/accumulate2 (or local2/4), preserving effective batch8 and384
  updates/epoch; choose settings BEFORE launch, not by mutating a pinned run.

TWO TRAINED ARMS / COMMON PREPARATION
  spatial vs guided, same source, same stored parameter count, sampling seed,
  update budget and EXACT initial function. NOT original-source equivalence.
  ONE common bounded512-update fit: spatial core to teacher full-Fre I/O on
  TRAINING inputs only. Freeze all retained tensors AND zero condition
  projections. Select best normalized feature L1 on10 train-side holdout
  probes, never a public test image; not an endless full-recovery gate.
  Both arms load this same selected state, fresh independent optimizers.
  In formal training condition projections learn immediately; the MAIN
  attention/value/readout path is nonzero throughout. No tiny residual gamma.
  Spatial control ignores L/H in core and freezes their unused front-end
  parameters. Guided unfreezes them; both retain identical serialized topology.
  Thus equal stored parameter counts do NOT mean equal active capacity,
  FLOPs, or trainable count. This contrast tests the observation-conditioned
  package, not a pure capacity-matched proof of correct guide correspondence.
  For a paper claim, add a same-guided-graph trained shuffled-guide control
  if promising; inference interventions alone cannot replace that control.

DEFAULT TRAINING (USER STARTS)
  Reduced data, five equal task families, noise25 ONLY, original split seed
  20261013. 3072 replacement draws/epoch; NOT a complete unique-image traversal.
  Same grouped10% train-side holdout370 fixed crops; NOT the public test set.
  Server patch192, batch8 x accumulation1; local batch2 x accumulation4.
  384 updates/epoch, 30 formal epochs EACH (60 total arm-epochs).
  Constant LR backbone5e-6 / retained active adapters+guide+tail1e-5 /
  new core5e-5. L1 only, AdamW .9/.999 eps1e-8 wd.01, BF16 training.
  All ACTIVE backbone weights unfrozen. Legacy unused checkpoint tensors
  remain frozen; spatial control additionally freezes unused guide tensors.
  Full pre-update FP32 validation exposes migration damage; numerical raw
  amplitude safety check only, not a hidden requirement to recover all tasks.
  Every5 epochs compare recent5 vs previous5; no automatic stop or LR decay.
  Log input/GT-fixed structure/affected/flat-region errors AND source errors.
  Regions are quantitative proxies, not semantic texture/rain ground truth.
  Best-macro + last ONLY. Foreground TQDM + console.log, CSV, history.json,
  gradient_history.json, five_epoch_report.json, pinned source/data/code hashes.
  Exact completed-epoch native resume includes optimizer and addressable draws.

COMMANDS (NO TRAINING WAS AUTOMATICALLY STARTED)
  Local: bash scripts/run_overlap_guided_fre.sh
  Server: bash scripts/run_overlap_guided_fre_server.sh
  Proposal only: append --arms guided
  Preview without creating files/training: append --dry-run
  Bounded migration + full initial RGB audit ONLY: append --prepare-only
  Resume exact recipe: append --arms guided --resume
  Interrupted preparation never silently restarts; choose a fresh tag.
  Source defaults to AFEM-best26 export/fallback checkpoint, NOT failed Fre
  replacement weights. Override --init-ckpt only with complete native carrier.
  No original-model continuation arm (already available from previous work).

INFERENCE / INTERVENTIONS
  bash scripts/evaluate_overlap_guided_fre.sh --ckpt PATH
  Default full LOL15, BSD68sigma25-68, Rain100L100; FP32 seed0, save PNGs.
  Add --tasks enhance denoise derain dehaze for all four public test sets.
  Full five incl GoPro611: --tasks enhance denoise derain dehaze deblur
    --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1
  Match the source model evaluation protocol, especially padding/tiling/noise.
  --intervention no_guidance: zero additive condition K/V (spatial arm also
    removes its S-derived condition; not a frequency-guide claim there).
  mean_guidance / shuffle_guidance: per-image guide maps, no batch shuffling.
  uniform_attention: average valid overlapping-neighbor values.
  shuffle_attention: mismatch content logits vs value positions within window,
    retain boundary validity mask and position bias; not an image permutation.
  identity_attention: select aligned K/V value, still project and run FFN/tail.
  bypass_core: return S from core, NOT undo trained backbone or recreate source.
  --levels 1 2 3 selects scales; altered-native metrics are sensitivity only.
  Every5 epochs10 rain+10 noise probes, attention modes in both arms, plus
  guide modes in guided. Large off/drop is dependency, NOT net improvement.

ACCEPTANCE
  Separate migration recovery from gains over source. Compare same-epoch,
  recent5 windows, full-image tests, and structure error vs degradation residue.
  Do not claim grid protection from attention maps or global PSNR alone.
  If guided fails to beat spatial or scrambled/mean guidance is equivalent,
  observation-conditioning has no demonstrated extra value; do not keep
  adding heads/FFT losses or extending epochs without revisiting the premise.
