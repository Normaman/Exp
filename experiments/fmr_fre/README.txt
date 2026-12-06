FMR-Fre v1: feature-domain mutual-revision replacement
===================================================

Purpose
-------
Replace ALL THREE complete Fre internals, rather than add a small gate to
FreRefine or restore an old FFT path. Explore whether low-prior-guided,
iterative candidate mutual revision is more useful than the previous
single-pass/subband-difference transport. This is a hypothesis, not a proven
improvement or a claim of publication-level novelty.

Paper / provenance
------------------
FMRNet: Image Deraining via Frequency Mutual Revision, AAAI 2024.
Official repository: https://github.com/kuijiang94/FMRNet
Paper: https://ojs.aaai.org/index.php/AAAI/article/view/29186
Inspected upstream: https://raw.githubusercontent.com/kuijiang94/FMRNet/main/FMRNet.py
Inspected raw-byte SHA256:
d51beb8cba9876d08dc9678b615ba3afbbcf5f0da49456c5577f9e97fc607150

This is an independent implementation/adaptation of the mechanism. It does
not bundle the upstream file or load official FMRNet weights. No top-level
license was found in the inspected repository; obtain appropriate permission
before redistributing upstream code. Do not use its erroneous README BibTeX
title (Magic ELF) as this paper's title.

What is retained / replaced
--------------------------
Carrier: existing AFEM best26 COMBINATION checkpoint, not pristine AdaIR.
Retain: Star encoder modifications, existing TKSA, bottleneck RFEM/AFEM,
        encoder/decoder topology, original outer RGB residual, trained Fre
        para1/para2 scales. All active parameters trainable.
Remove at fre1/fre2/fre3: FFT mask/front guide attention/FreRefine/tail CA.
New: Haar four-band analysis -> candidate/prior extraction -> 3 successive
     mutual-revision cells -> learned four-band update -> inverse Haar ->
     para2*S + para1*new_payload.
The old Fre body is NOT executed, even as a parallel teacher/branch.

Each Fre
--------
 S ---------------- Haar(LL,LH,HL,HH) --------------------+
 |                                                       |
 | LL + Haar-LL(resized degraded RGB) -> low prior A       |
 | concatenated four feature bands -> shared stem -> R,B  |
 |                                                       |
 | Repeat three independently parameterized cells:        |
 |   A -> separate fusion/RCAB-D -> R1 and B1              |
 |   Q=R1, K/V=B1 -> attention/RCAB-D -> B2                |
 |   Q=B2, K/V=R1 -> attention/RCAB-D -> R2                |
 |   concatenate(R2,A) -> convolutional revision -> A2     |
 |                                                       |
 | concatenate(B_final,R_final,A_final) -> channel norm   |
 | -> one zero-initialized 1x1 readout -> four updates     |
 | -> inverse Haar -> payload                            |
 +--> para2*S + para1*payload ----------------------------+

Subtle official-code detail: STEM_att's first candidate provides query and
its internal residual; the second provides K/V. CRM adds the result to the
SECOND candidate. This convention and sequential B-then-R order are retained.
This is channel attention, NOT spatial pixel retrieval. The local convolution
paths vary by position, but no claim of per-pixel sparse attention is made.

Changes versus official full FMRNet
----------------------------------
1. Feature Haar at three decoder locations, not one image-level deraining net.
2. Hidden widths 96/96/48, three cells EACH. Official model uses a different
   global depth/width. Added input/readout channel normalization stabilizes
   feature adaptation. No unused upstream modules or parameters are included.
3. Low prior includes current LL and resized observed RGB LL, with signed
   Haar coefficients; no abs() and no semantic high=degradation assumption.
4. All four final feature-band updates are learned jointly from A/R/B. This
   differs from the official background/rain image reconstruction heads.
5. Pixel L1 only, for all five tasks. No official deraining-specific loss or
   task labels are needed at inference. No FFT/gradient auxiliary loss yet.
6. B/R are restoration/correction CANDIDATES. There is no independent
   decomposition supervision: do not call them verified clean/rain maps or
   claim they have solved structure/degradation separation.

Initialization and interpretation
--------------------------------
Non-Fre source tensors and learned para1/para2 are copied exactly. Each Fre
has one final zero readout, not two serial zero gates. Therefore initial
output is para2*S, NOT the original complete Fre nor an identity S. Readout
gradients open on the first update; interior gradients follow. No fitting.
Fresh AFEM source is used, NOT the last failed replacement checkpoint.

CPU five-real-crop smoke (one per task, NO optimizer): macro delta about
-0.14217 dB; noise +0.01217, rain -0.16956, haze -0.52619, blur -0.20245,
low-light +0.17518. This is INITIALIZATION ONLY, too small to infer benefit.
All formal runs first record the full 370-crop initial metrics and a raw
amplitude audit. There is no PSNR gate pretending new weights must already
match the source, but catastrophic raw/nonfinite output stops execution.

Experiments
-----------
full: all mutual-attention and low-prior feedback edges enabled.
self: replaces direct cross-candidate attention by self-attention. Common
      prior/feedback coupling is STILL present; NOT a fully independent model.
no_feedback: computes but zeroes low-prior revision, holding A constant.

All arms have identical parameter capacity/construction RNG and zero initial
outputs. no_feedback retains feedback tensors as a zero-effect capacity
control; they receive zero gradients. Same parameter count does not mean
identical effective capacity or exactly identical runtime.
Default launcher runs ONLY full. Existing source test/continuation results
can be reused for context; no original-model retraining is queued here.
To establish mechanism benefit, compare full against matched-budget self /
no_feedback with the SAME data, source, seed and LR; require both restoration
metrics and intervention evidence. Merely recovering lost PSNR is insufficient.

Commands (none is run automatically)
-----------------------------------
Local GPU:
  bash scripts/run_fmr_fre.sh
Server /root/Exp RTX4090:
  bash scripts/run_fmr_fre_server.sh
Dry run (read-only):
  bash scripts/run_fmr_fre_server.sh --dry-run
Optional queued matched-budget controls (30 epochs EACH, 90 total):
  bash scripts/run_fmr_fre_server.sh --tag fmr-fre-ablation-v1 --arms self no_feedback full
Exact native resume (same recipe, source and code only):
  bash scripts/run_fmr_fre_server.sh --resume
CPU real-pair initialization smoke:
  bash scripts/run_fmr_fre.sh --audit-only --audit-per-task 1

30 epochs, 3072 replacement-sampled examples/epoch, 192px crops, server
batch8/accumulate1 (384 updates/epoch; 11520 total), BF16. Local b2/acc4 has
the same effective batch, not guaranteed bit-identical optimization. Five
equally sampled task families, noise25 only; REDUCED data, NOT full training
sets. Constant LR: original backbone 5e-6, retained adapters/scales 1e-5,
new Fre modules 5e-5. No LR decay or automatic early stop. RTX4090 batch8
peak memory has NOT been benchmarked for this new operator while GPU busy;
if it OOMs, use a FRESH tag with --batch-size 4 --accumulate-grad-batches 2.
No run silently downgrades batch or changes LR mid-experiment.

Validation and records
----------------------
Fixed grouped reduced-train 10% holdout: 100 noise +20 rain +162 haze +40
blur +48 enhancement =370 center crops. Not the public test sets. Current
candidate is recomputed FP32/no-TF32 every epoch; source metric cache uses
exact source/data/protocol/code identity. Best macro-delta and last only.
Every five epochs: informational 5-vs-5 trend and 10 rain/10 noise crops with
no_mutual/no_feedback/no_prior/shuffle_prior/off interventions. Save actual
final-image changes and fixed-region gradient/error proxies. Empty structure
masks are omitted, not replaced by a misleading zero. These are diagnostic
proxies, NOT semantic annotations or proof that a specific layer erased grids.

Results: experiment_results/fmr_fre/<tag>/<arm>/
  configuration.json, initialization_load.json, initial_metrics.json,
  initial_scale_audit.json, history.json, gradient_history.json,
  five_epoch_report.json, console.log, complete.json (only on normal finish).
Weights: experiment_checkpoints/<tag>-<arm>/best-macro-*.ckpt and last.ckpt.
CSV: experiment_logs/<tag>-<arm>/version_0/ (separate for every arm).

Public test (full sets, noise25, full GoPro611; save restored images):
  bash scripts/evaluate_fmr_fre.sh --ckpt PATH_TO_NATIVE.ckpt --save-images
Override server test location with --data-root /actual/test/path or
ADAIR_TEST_ROOT. Wrapper defaults to local /home/ecust/project/data/test.
GoPro uses tile256/overlap32; compare source with the SAME tiling protocol.
Use --intervention no_mutual --levels 1 2 3 to audit a trained full model;
give every intervention its OWN --result-name to avoid output collision.

Do not claim improvement until matched public tests and image24 ROI confirm
background protection WITHOUT merely keeping more rain/noise residual.
