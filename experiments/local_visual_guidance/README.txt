LOCAL VISUAL GUIDANCE v1 -- a supervised-condition PILOT, not a finished paper module

DECISION
No CLIP text/image encoder is added. Start from AFEM-best26, not a failed BCR,
CSA or FMR checkpoint. Keep all three existing Fre modules, Star encoder,
TKSA, bottleneck RFEM/AFEM and the original decoder. No teacher fitting.
This study tests whether explicit local-demand supervision improves a condition
that controls an actual recovery operator. It does NOT introduce a new complete
Fre replacement and does NOT establish semantic structure/degradation separation.

REFERENCE AND DIFFERENCES
MGN-AIR: Beyond Uniform Restoration: Empowering All-in-One Restoration with
Pixel-Level Multimodal Guidance, arXiv2608.09482:
https://arxiv.org/html/2608.09482
Borrowed idea: explicitly supervise a local visual prompt and let it control
recovery. We do NOT reproduce its MGB/VPGM/MGM/PLRM, Fourier matching, text
guidance, or reported performance. No code from that paper is copied here.
Its first-stage target uses per-image min-max normalized RGB differences.
Our pilot instead uses a fixed smooth magnitude mapping and an existing AFEM
kernel; these are engineering adaptations that require their own validation.

FLOW
degraded RGB -> unchanged encoder/latent -> existing RFEM -> feature S
                                                         |          |
                         existing norm -> STOP GRAD -> visual head   |
                                                 -> map M           |
                                                         |          |
                            existing AFEM correction kernel dK <----+
                                                         |
                         M controls neighbour redistribution of dK
                           with center compensation (sum preserved)
                                                         |
                                  existing AFEM aggregation + S
                                                         |
                             unchanged Fre1/decoder/Fre2/Fre3/output

The map is produced at bottleneck resolution: patch192 ->24x24. It is spatially
varying on that FEATURE grid, not a full-resolution pixel-wise rain mask.
RFEM/AFEM context is already present; this pilot does not add a restoration
image branch, a second encoder, experts, or a new high-frequency path.

TARGET AND LOSS
At all FIVE tasks equally, with no task-label input:
  e = area_reduce(mean_RGB(abs(degraded - GT)))
  M_target = e / (e + tau), tau=.05 in0..1 RGB units
ABS is computed BEFORE reducing resolution to avoid cancelling Gaussian noise.
There is no per-image min/max normalization, task-specific loss gate or text.
M_target measures CORRECTION MAGNITUDE. It is not confidence, a texture mask,
semantic clean/rain labels, or a proof that a region should be smoothed.
Uniform Gaussian noise can legitimately yield a nearly uniform coarse target;
this pilot may therefore offer little for noise/texture discrimination.

unsupervised: final RGB L1 only (the map is learned through restoration).
supervised: final RGB L1 + .01 * L1(M, M_target).
Both have identical architecture/capacity, source/seed, initial outputs, draws,
effective batch, LR and optimizer-update budgets. No original continuation arm.
All active carrier weights remain trainable through restoration L1. The new
head reads a descriptor detached AFTER the inherited norm: auxiliary gradients
update only new head parameters, not the pretrained norm/encoder/decoder.
Restoration gradients still train the head and existing kernel/value pathways.
The loss weight is fixed, not automatically adapted to validation. Sparse
training probes report the weighted auxiliary/main gradient ratio AT the map;
this is not an all-layer gradient bound or a task-conflict diagnosis.

OPERATOR
For each kernel offset, normalized squared radius rho lies in0..1:
  gain = exp(log(2) * (2M-1) * rho)
  change = dK * (gain-1)
  dK_new = dK + change - delta_center * sum_offsets(change)
Neighbour gains range from.5 to2; the center correction preserves each signed
kernel's original coefficient sum (DC response, up to FP32 roundoff).
This changes relative neighbour allocation rather than just scaling the final
output. It is a fixed radius-based prior, NOT learned semantic matching or the
formula of MGN-AIR. Retaining DC does not guarantee edge/grid preservation.

INITIALIZATION
New output head is zero, M=.5, gain=1 and change=0 exactly. All original tensor
values/names remain unchanged. Tested FP32/BF16 tiny models have bitwise source
outputs at initialization. There is no second zero residual gate. Earlier head
layers get zero gradients on the first step and open once its output opens.
Before formal updates the full370 fixed crops are checked in FP32, including
an initial source-delta check. Unexpected initial damage raises an error;
there is no automatic fitting or extra training to hide migration loss.

RECIPE
Reduced Train dataset, five equiprobable task families, denoise25 only,
3072 replacement draws/epoch; grouped10% holdout seed20261013 (370 crops).
Patch192, fixed effective batch8: local2xaccum4, server8xaccum1.
30 NEW epochs EACH =384 updates/epoch,11520 updates per arm. Both arms together
are60 arm-epochs; this is a pilot budget, not a claim of full convergence.
Constant AdamW LRs backbone5e-6, retained frequency/AFEM/adapters1e-5,
new visual head5e-5; all ACTIVE backbone weights unfrozen.
No FFT/gradient/CLIP loss. No LR decay, automatic early stop or per-task best.
Foreground TQDM plus console.log; native same-recipe completed-epoch resume.

COMMANDS (nothing starts on import/sync)
Local preview:
  bash scripts/run_local_visual_guidance.sh --dry-run
Local two-arm queue:
  bash scripts/run_local_visual_guidance.sh
Server preview:
  bash scripts/run_local_visual_guidance_server.sh --dry-run
Server two-arm queue:
  bash scripts/run_local_visual_guidance_server.sh
Run only one arm explicitly:
  bash scripts/run_local_visual_guidance_server.sh --arms supervised
Native resume one arm:
  bash scripts/run_local_visual_guidance_server.sh --arms supervised --resume
Changed budget/LRs need a fresh tag. Do not change signed experiment packages.
Busy-GPU checks refuse overlap and never stop another process. No nohup/pipe.

DIAGNOSTICS
Every epoch: five-task PSNR/SSIM plus map MAE, mean/spatial variation, target
variation and Pearson correlation (with valid fraction for nonconstant maps).
Every5 epochs: recent5 vs previous5 report, no automatic action; on10 heldout
rain/10noise crops compare native with:
  identity_condition: M=.5, removes redistribution but K remains trained
  image_mean: preserve per-image mean map, remove spatial variation
  shuffle_condition: roll predicted map within each image
Report final output PSNR/RMS and FP32 keep-structure/affected/flat proxies.
Also log kernel relative change and coefficient-sum error. Interventions are
inference distribution shifts, not substitutes for the two trained arms.

CONTINUATION CRITERIA (human decisions, NOT auto-stop rules)
1. Compare supervised with unsupervised, not only with the old AFEM source.
2. A lower map error is insufficient; restoration and background structure
   must improve without increased degradation residuals or other-task damage.
3. If spatial mean/shuffle barely affects output, do not claim local guidance.
4. If maps learn but recovery worsens, question the magnitude proxy or the
   radius-based operation; do not simply raise the auxiliary weight.
5. Rain24/74 are public-test diagnostics only, never training/selection masks.
6. A positive pilot still requires capacity/operation controls before a paper
   claim. This small added head is not being presented as a sufficient novelty.

OUTPUTS
experiment_results/local_visual_guidance/<tag>/<arm>/:
  configuration.json, initial_metrics.json, initial_scale_audit.json,
  initialization_load.json, history.json, five_epoch_report.json,
  gradient_history.json, console.log, complete.json
experiment_logs/<tag>-<arm>/version_0/metrics.csv
experiment_checkpoints/<tag>-<arm>/{best-macro-*.ckpt,last.ckpt}

PUBLIC TEST (default full LOL15/BSD68sigma25-68/Rain100L100, FP32, seed0, PNGs)
  bash scripts/evaluate_local_visual_guidance.sh --ckpt PATH.ckpt
  bash scripts/evaluate_local_visual_guidance.sh --ckpt PATH.ckpt --intervention image_mean --result-name image-mean
  bash scripts/evaluate_local_visual_guidance.sh --ckpt PATH.ckpt --intervention shuffle_condition --result-name shuffled
All5 can be requested with --tasks enhance denoise derain dehaze deblur and
explicit GoPro tile flags. Validation crops are not public-test scores.
Inference requires only the degraded image; GT enters only training/evaluation
losses/metrics. Static/random/CLIP prototype controls are NOT added in this
first visual-condition pilot and should remain a separate future question.
