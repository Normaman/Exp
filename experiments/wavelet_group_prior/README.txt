Wavelet Group Prior V1 — independent three-arm restoration experiment
====================================================================
Design recorded:2026-12-08. Implemented and CPU-tested, NOT formally trained.
Previous wavelet_proximal code/checkpoints/configurations are unchanged.
See validation_plan.json for evidence status and the order of verification.

1. Question and relation to the previous experiment
-------------------------------------------------
The previous no-shrink core is a linear map for fixed trained weights/input
shape. Its conditional arm obtains nonlinearity mainly from soft-thresholding,
whose final-image sensitivity was weak. This does NOT prove linearity caused
all performance loss or that the entire carrier network was linear.

The next question separates nonlinear recovery capacity from group support:
  pointwise: original conditional coefficient shrinkage, no added restorer.
  nonlinear: ordinary coefficient-domain nonlinear restorer + scalar shrink.
  group: EXACT same nonlinear restorer + group-support shrinkage.

nonlinear vs pointwise asks whether more nonlinear restoration capacity helps.
group vs nonlinear asks whether jointly deciding coefficient support helps.
All trainable shapes and initial weights match between nonlinear/group. They
do NOT have matched FLOPs, runtime or activation memory. Pointwise stores the
same extra restorer tensors for common initialization, but freezes/bypasses
them: its effective capacity is SMALLER, explicitly reported, not hidden.

2. Actual architecture — three COMPLETE Fre chains replaced
-----------------------------------------------------------
S -> signed fixed Haar -> channel-major four-band pack Z -> A0=0
At each of two iterations:
  r_t = Z - D(A_t)
  U_t = A_t + eta_t D^T(r_t)
  V_t = U_t                              [pointwise]
      = U_t + .1 R_t(U_t,Z)              [nonlinear/group]
  A_(t+1) = soft_threshold(V_t,tau_t)     [pointwise/nonlinear]
          = V_t * relu(1-tau_t/xi_t)     [group]
Then D(A2) -> inverse Haar -> copied LINEAR output P
     -> para1*P(payload) + para2*S -> existing decoder.

D/D^T use the EXACT same grouped convolutional dictionary Parameter. The
positive, conservatively bounded step and input-only local threshold recipe
are reused from hash-pinned wavelet_proximal/operators.py. No independently
learned A/B gradient operators are introduced in this round.
R_t is a normal grouped PW/GELU/DW3/GELU/PW network on group-normalized U/Z,
full coefficient width; .1 is FIXED, not a trainable zero gamma. Last weights
are NONZERO. Interior layers have first-backward gradients when enabled.
Different scales and iterations have separate R weights. Haar/dictionary
groups contain all four subbands of up to8 feature channels; this is not a
semantic decomposition of rain/noise/texture. No narrow 64-channel value path.

The group graph is computed ONCE per Fre forward from Z, stop-gradient:
25 sliding offsets are Cartesian {-4,-1,0,1,4}^2 in Haar coordinates.
Metric combines normalized local-structure difference, local-level difference,
and .25 times squared log-scale difference. It is a fixed nonparametric metric,
not a learned Q/K matcher, clean teacher, or calibrated degradation confidence.
Self is excluded when valid peers exist; 1x1 uses self fallback. Invalid
coordinates have zero weight, no image wrap. Softmax weights use all valid
candidates; this is not Top-k, full-image search, or official CircAtt.

For coefficient channel j and position p:
  xi_j(p)^2 = .5*|V_j(p)|^2 + .5*sum_q w_pq*|V_j(q)|^2.
Related positions help decide which coefficients survive; their signed VALUES
are NOT averaged into the center. This is the core distinction from earlier
reference-value aggregation. Group shrink alone preserves the proposal's
sign and cannot create a coefficient from zero. R and dictionary reconstruction
can change content/signs; the full block does NOT guarantee original image
phase, grid continuity or semantic background preservation.
Repeated rain can also form groups; grouping can reinforce degradation or
misclassify rare/nonrepeating details. Self-similarity is evidence, not truth.

General overlapping/input-adaptive group shrink is only a proximal-INSPIRED
operator, not an exact solution of a fixed convex problem. Adding R_t also
removes any claim that the full iteration is the exact PGD of the old objective.
Neither internal residual decrease nor stronger shrinkage guarantees better
restoration. No convergence guarantee or physical forward model is claimed.

Outside Fre, AFEM-best26 carrier (Star encoder, existing TKSA, bottleneck
RFEM/AFEM, encoder/decoder) is preserved bitwise at load time. Inside all three
Fre: old RGB FFT guide, masks, front guide CA, FreRefine, tail CA are absent.
Only para1/para2 and old FreRefine.proj LINEAR initialization are retained.
No extra RGB output, expert branch, old Fre inference fallback or extra loss.
This is NOT original-AdaIR-only initialization or a StarIR checkpoint transfer.

3. Shared migration, fair settings, and the learning-rate correction
------------------------------------------------------------------
ONE common maximum512-update fit with BOTH R and shrinkage disabled. R params
are frozen during this common fit. Only new dictionary/step/threshold/output
parameters are eligible; source scales/outside tensors stay frozen. Threshold
params receive zero fitting gradients while disabled. Fitting selects the best
equal-task feature error on10 fixed training-side holdout probes. It uses
teacher Fre inputs, so it does NOT promise equality on the student chain.
Each arm receives EXACT same fitted float tensors (digest recorded), only arm
marker differs. Activating the arm priors changes initial functions. Full
pre-update validation reports actual damage; safety gates only reject bad
numerics, not a hidden PSNR threshold. A partial fit never silently restarts.

Formal fresh AdamW per arm; all ACTIVE backbone/retained modules unfrozen:
  backbone             5e-6
  retained Fre gains   1e-5
  AFEM/Star adapters   5e-5
  new Fre restoration  5e-5
The adapter group restores its old successful AFEM continuation rate. Previous
wavelet_proximal had instead put these adapters at1e-5. Therefore, its OLD
trained results are historical context, NOT the matched pointwise control of
this study. All THREE new arms share the corrected rates, source and budget.
No LR decay, automatic stopping, auxiliary FFT/gradient/structure loss, or
task-specific inference label is introduced. Training loss is final RGB L1.

Reduced training root; five task families equally probable, noise25 only.
Scene-grouped10% holdout;3072 replacement draws/epoch; patch192; effective
batch8;384 optimizer updates/epoch. Local b2/acc4/workers2; server b8/acc1/
workers8. BF16 backbone, FP32 coefficient solver and validation. 30epochs PER
arm,90 total arm-epochs if running all three, not30 total. Original continuation
is NOT repeated. No GPU batch8 memory/time measurement has been performed for
this new graph/CNN block; do not infer VRAM from previous modules. If it OOMs,
use a NEW tag and b4/acc2, keeping effective batch8, not silent configuration edits.

4. What is measured and what would count as useful evidence
---------------------------------------------------------
Full fixed-crop holdout initial/every epoch; best macro + last, CSV, console.
Five-epoch reports are advisory; no automatic stop or LR change. Every5epochs,
first10 noise +10 rain crops test no_shrink/no_nonlinear/one_step/no_feedback;
group additionally tests identity_groups/uniform_groups/shuffle_groups.
identity_groups uses EXACT scalar shrink path: for identical weights it is
bitwise equal to nonlinear, not merely approximately identity interpolation.
Group operations have no additional parameters, so this counterfactual does
not disable a separately learned matching head.

Reports include nonlinear correction RMS, group-vs-scalar coefficient RMS,
group effective neighbor count, invalid-coordinate mass, actual steps,
relative coding residual, code-zero fraction and fixed GT-defined structure/
affected-region metrics. These are NOT proof of semantic texture protection.

Interpretation order:
  1. nonlinear > pointwise: nonlinear capacity helps; no group claim yet.
  2. group > nonlinear: potential group-support contribution, equal budget.
  3. identity/uniform/shuffle interventions weaken the gain: support correct
     use of groups; alone still not a training ablation or test result.
  4. Public rain/noise + fixed image24/74 ROIs: improve structure error without
     extra rain residue; then check fog/LOL/blur to rule out task trade-off.
  5. Only after this, consider learned grouping or a different gradient update.
Do NOT add DGUNet-style updates, extra losses or new dictionaries in this round.

5. User-launched commands — no training on import/check
------------------------------------------------------
Current user-selected server experiment (2026-12-08): nonlinear + group ONLY,
20epochs EACH =40 total arm-epochs, pointwise postponed. Dedicated entry:
  bash scripts/run_wavelet_group_prior_pair20_server.sh
Native epoch-complete resume of just the interrupted arm:
  bash scripts/run_wavelet_group_prior_pair20_server.sh --arms group --resume
Tag:wavelet-group-prior-4090-pair20-v1. This wrapper overrides the generic
30epoch/three-arm defaults below; it does not launch automatically.

All three local arms sequentially:
  bash scripts/run_wavelet_group_prior.sh --arms pointwise nonlinear group
Prioritize the SAME-CAPACITY question first (60 total arm-epochs):
  bash scripts/run_wavelet_group_prior.sh --arms nonlinear group
Proposal only (does not establish group contribution):
  bash scripts/run_wavelet_group_prior.sh --arms group
Server AFTER explicit sync, not auto-deployed by this implementation:
  bash scripts/run_wavelet_group_prior_server.sh --arms pointwise nonlinear group
Read-only check, writes no result/weight files:
  bash scripts/run_wavelet_group_prior.sh --dry-run
Common fitting + selected arm initial audit, NO formal training:
  bash scripts/run_wavelet_group_prior.sh --arms group --prepare-only
Then run same tag/options without --prepare-only to use completed preparation.
Native completed-epoch resume (server must use server entry/defaults):
  bash scripts/run_wavelet_group_prior.sh --arms group --resume
Old wavelet/directional/official checkpoints cannot serve as native resumes.
GPU process guard refuses overlap; it never stops someone else's process.

Source auto-detection: native AFEM-best26 export or original native checkpoint.
If moved: --init-ckpt /actual/path/to/AFEM-best26.ckpt. No silent fallback to
official AdaIR, old failed replacements, or an unrelated StarIR checkpoint.
Recipes pin code/source/lists. Change tag if changing any setting or code.

Public full rain/noise25/LOL with PNG output:
  bash scripts/evaluate_wavelet_group_prior.sh --ckpt ACTUAL_TRAINED_PATH
Distinct --result-name per checkpoint/intervention; to extend tasks explicitly
override --tasks enhance denoise derain dehaze deblur (full611 GoPro is slow).
Native group counterfactual: --intervention identity_groups --levels 1 2 3.
Prepared-only files rejected. Code fingerprints must match the trained recipe.

Results: experiment_results/wavelet_group_prior/TAG/ARM/
Common fit: experiment_results/wavelet_group_prior/TAG/_shared_preparation/
Weights: experiment_checkpoints/TAG-ARM/{best-macro-*.ckpt,last.ckpt}
CSV: experiment_logs/TAG-ARM/version_0/metrics.csv

6. References and implementation verification
---------------------------------------------
GroupCDL: Interpretable Denoising and Compressed Sensing MRI via Learned
Group-Sparsity and Circulant Attention (IEEE TCI2025; arXiv version inspected):
  https://arxiv.org/html/2407.18967v2  equations6/7/10, sectionsII-A/III-A.
  https://github.com/nikopj/GroupCDL  official Julia implementation.
Our fixed-metric 25-offset graph, Haar feature domain, two tied-dictionary
updates, extra ordinary R, and five-task blind setting differ from the paper.
This is an independent group-prior adaptation, NOT a reproduction. Its
denoising/MRI results do not prove rain/fog/LOL gains or novelty of this module.

Verified locally:40 new CPU tests,85 with unchanged wavelet_proximal,
directional_band_recovery and directional_band_takeover regression tests.
Checks cover coupled peer gradients, boundary masks, exact identity-group
control, no signed averaging, active gradients, shared preparation, native
optimizer/epoch resume, strict arm markers and read-only CLI. Native AFEM
weights strictly loaded; full-size group model CPU-BF16 forward/backward on
32x40 finite, no missing active gradients. Pointwise27,326,311 ACTIVE params;
nonlinear/group27,906,919 ACTIVE params each (same total27,906,919 stored).
Their new Fre core/output params are1,569,792; pointwise active new989,184.
No formal migration/training, public image test, GPU benchmark, server sync,
deletion or changes to previous experiments were performed in this delivery.
