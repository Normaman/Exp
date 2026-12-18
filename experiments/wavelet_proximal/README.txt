Wavelet Proximal Dictionary Recovery — V1
========================================
Design recorded: 2026-12-07. Status: implemented prototype; NOT trained or
validated for restoration gains. Do not describe code checks as improvement.
Keep this record when syncing to the server. Future work should check
validation_plan.json before proposing/repeating an experiment.

Verification completed locally:20 new CPU tests;45 combined with unchanged
directional/takeover suites. Covers true adjoint, conservative step, active
gradients, exact shared fit reuse, checkpoints, optimizer/epoch resume and
read-only CLI. Real AFEM-best26 weights strictly loaded; full-size model CPU
BF16 forward/backward on32x40 finite, no missing active gradients. Script
syntax/compile/read-only actual-data launch passed. Total27,326,311 active
parameters, including989,184 new Fre core/output parameters (counts include
copied linear output tensors). No formal training, real fitting, GPU memory
benchmark, public test, remote sync, or server process change was performed.

1. The NEW question (not a new name for previous attention)
--------------------------------------------------------
Can an explicit representation-residual feedback loop and a learned coefficient
prior improve restoration, compared with the SAME dictionary/iteration count
without shrinkage? Previous experiments covered directional subtraction,
dynamic cross-band kernels, joint-band attention, intra/cross-band splitting,
learned lifting, and feature/reference gates. They did NOT implement this tied
convolutional dictionary + coefficient proximal iteration. That is a project
implementation distinction, NOT a claim of literature novelty.

Haar is retained. It is invertible coordinates, NOT a clean/degradation split.
Neither sparsity nor dictionary coefficients are certified structure/rain/noise.
Rain itself can be sparse. The proposal can fail by removing fine structures.

2. Actual inference path at EACH fre1 / fre2 / fre3
--------------------------------------------------
current feature S
  -> fixed signed Haar (LL / column difference / row difference / HH)
  -> channel-major pack Z (each feature group includes ALL FOUR subbands)
  -> A0 = 0
  -> repeat t=0,1:
       representation residual r_t = Z - D(A_t)
       gradient proposal U_t = A_t + eta_t D^T(r_t)
       coefficient update A_(t+1) = soft_threshold(U_t, eta_t lambda_t(Z))
  -> D(A_2) -> unpack -> inverse Haar -> linear output P
  -> para1 * P(payload) + para2 * S
  -> original decoder continues

D is a grouped 3x3 conv_transpose2d. D^T uses conv2d with the EXACT same
Parameter, not an independently learned encoder. Each group contains up to
eight feature channels, all four subbands, and a 3x3 coefficient neighborhood.
There is no 64-channel value bottleneck or low/high attention merge.
Dictionary is square in channel count, spatially convolutional; this is NOT
an overcomplete-dictionary implementation. Initial center atoms use a fixed
orthogonal Hadamard mixer, then ALL dictionary kernel entries are trainable.
The same dictionary is shared across two iterations at a scale, NOT across
three scales. Thresholds and step sizes can differ across iterations.

Step eta_t = .99 * sigmoid(step_logit_t) / L_bound. The detached conservative
bound sums per-offset matrix-norm upper bounds, squares the sum, and includes
a floating-point margin. Unit tests check adjointness and data-error decrease
for threshold-free steps. The bound can be conservative and slow adaptation;
log its value and effective steps rather than assuming two updates converge.
FP32 solver algebra prevents cancellation in r_t under BF16 backbone AMP.

Lambda_t(Z) is positive softplus atom strength times local observed-feature
RMS times a learned local factor in [.5,1.5]. It never uses GT, a task ID, or
known noise sigma. This is an adaptive regularization strength, NOT a calibrated
degradation probability. RMS is detached. It still creates spatial adaptation
even when the learned condition factor is constant; mean/shuffle interventions
therefore act on BOTH RMS and the condition factor. They test the full local
threshold field, not the learned condition branch alone.

For fixed positive lambda, this is the proximal-gradient step for
  1/2 || Z - D(A) ||_2^2 + sum lambda * |A|.
Here lambda and eta vary by learned stage, and the outer network also learns.
Do not claim convergence to one fixed objective, a physical image-degradation
model, or a guaranteed restoration optimum. Lower representation error alone
can simply mean copying the degraded/current feature more faithfully.

All three COMPLETE Fre chains are replaced: no raw RGB FFT guide, soft cutoff,
front low/high cross attention, old FreRefine, or tail channel_cross_agg.
Only para1/para2 and old FreRefine.proj LINEAR weights initialize the new
interface. That projection is no longer followed by old tail CA. Initial
source-output equivalence is NOT promised; actual damage must be measured.
Outside Fre: existing AFEM/Star-L2/TKSA carrier and pretrained tensors remain
unchanged at load time. This is NOT an original-AdaIR-only carrier or a StarIR
weight initialization. Formal training unfreezes all active carrier weights.
No new RGB head, permanent teacher, expert routing, learned residual gamma,
frequency/edge/structure auxiliary loss, or task-specific inference branch.

3. First paired verification (original continuation is NOT repeated)
------------------------------------------------------------------
no_shrink: same dictionary, two feedback steps; all thresholds multiplied by0.
conditional: same tensor shapes and computations; learned local thresholds.
Control computes condition paths but their functional gradients are zero.
Thus raw parameter counts/computed path match, effective capacity does NOT.

ONE common threshold-OFF functional fit, maximum512 optimizer updates.
Only new Fre core/output fitted, source scales/outside weights frozen.
Select by equal-task feature error on ten fixed training-side holdout crops.
Both arms receive EXACT same fitted floating-point tensors (digest recorded),
only integer arm marker differs. Conditional threshold is then enabled, so
initial functions are deliberately not identical; full pre-update validation
records this difference. Do not compare only final PSNR without initial scores.
Fitting is migration, not evidence for method effectiveness. No indefinite
fitting, no hidden large task-PSNR gate, no automatic retry after interrupted fit.
Preparation is checked/locked; partial fit requires a fresh tag.

Each arm:30 NEW formal epochs, fresh AdamW, L1 only. All active weights train.
Constant LR: backbone5e-6 / retained1e-5 / new dictionary5e-5; no LR decay or
automatic early stop. Reduced training set, fixed seed20261013; five equal
task families with noise sigma25 only;3072 draws/epoch, effective batch8,
384 optimizer updates/epoch. Local batch2 x accumulate4; server batch8 x1.
Patch192, BF16 mixed backbone, FP32 solver/validation. Batch8 4090 memory and
speed are NOT benchmarked yet; do not infer fit from prior operators' memory.

Validation uses grouped10% training-side holdout (fixed crops), NOT public
test datasets. Full initial + every-epoch five-task validation; history/CSV;
best macro-delta + last saved. Compare adjacent five-epoch averages; report
only, no auto-stop/LR decision. Every5 epochs on first10 noise +10 rain crops:
native vs no_shrink / mean_threshold / shuffle_threshold / one_step / no_feedback.
These small fixed probes are causal sensitivity clues, not test performance.

Interpretation rules:
- conditional must beat no_shrink under the SAME source/budget/protocol to
  support an added coefficient-prior benefit; merely recovering fit damage
  or beating one initial checkpoint is insufficient.
- Zeroing shrinkage has little effect AND lambda approaches0: the prior is
  not being used; do not rebrand dictionary fitting as successful disentangling.
- Local threshold shuffling has little effect: no local-condition claim yet.
- One-step/no-feedback changes output: shows feedback is used, not necessarily
  that it improves PSNR or protects structure.
- Data residual falls but image metrics/keep-gradient error worsen: internal
  coding improves while restoration fails; do not keep adding epochs by default.
- Rain/noise gain with fog/LOL collapse is not a successful five-task method.
- No-feedback/threshold interventions do not diagnose the entire Fre contribution;
  identity_restorer and bypass_fre are different interventions (P/gains remain
  in the former). No inference hook changes permanently mutate weights.

4. Commands (user launches; this delivery launches NO formal training)
-------------------------------------------------------------------
Local pair (30epochs EACH,60 total arm-epochs):
  bash scripts/run_wavelet_proximal.sh --arms no_shrink conditional
Local proposal only:
  bash scripts/run_wavelet_proximal.sh --arms conditional
Server pair after syncing (NOT synced automatically by this delivery):
  bash scripts/run_wavelet_proximal_server.sh --arms no_shrink conditional
Read-only launch recipe:
  bash scripts/run_wavelet_proximal.sh --dry-run
Prepare + full initial audit only, no formal optimizer updates:
  bash scripts/run_wavelet_proximal.sh --arms conditional --prepare-only
Then launch the SAME command without --prepare-only to use completed preparation.
Resume an epoch-complete native arm, same tag/recipe:
  bash scripts/run_wavelet_proximal.sh --arms conditional --resume
Server resume uses server entry, not local defaults. Do not resume an old
directional/wavelet/official checkpoint as a native optimizer checkpoint.

Source auto-detection requires AFEM-best26 native checkpoint. If relocated:
  --init-ckpt /actual/path/to/native-AFEM-best26.ckpt
Never silently fall back to ckpt/adair5d.ckpt or a failed replacement run.
Tag/path/code/list/source hashes protect against accidental overwrite/reuse.
The runner shows a progress bar and also writes console.log in the results.

Rain/noise25/LOL public whole-image tests + saved images (actual trained path):
  bash scripts/evaluate_wavelet_proximal.sh --ckpt ACTUAL_NATIVE_TRAINED_PATH
Use a distinct --result-name for each checkpoint/intervention. To add fog/blur,
override --tasks enhance denoise derain dehaze deblur; full GoPro needs more time.
For no_shrink intervention append --intervention no_shrink. Specify --levels
1/2/3 to localize a scale. The evaluator rejects prepared-only checkpoints.
Do not change source code between training and evaluation: code hashes pinned.

Results: experiment_results/wavelet_proximal/TAG/ARM/
Common fit: experiment_results/wavelet_proximal/TAG/_shared_preparation/
Weights: experiment_checkpoints/TAG-ARM/{best-macro-*.ckpt,last.ckpt}
CSV: experiment_logs/TAG-ARM/version_0/metrics.csv

5. Reference and what is NOT borrowed
------------------------------------
DCDicL (CVPR2021), Deep Convolutional Dictionary Learning for Image Denoising:
https://github.com/natezhenghy/DCDiCL_denoising
https://openaccess.thecvf.com/content/CVPR2021/papers/Zheng_Deep_Convolutional_Dictionary_Learning_for_Image_Denoising_CVPR_2021_paper.pdf
Reference for learned convolutional coding/prior, NOT a reproduction of its
alternating dictionary/code solvers or image-wise dictionary prediction.
That denoising system uses noise-level conditioning; ours must remain blind.

RCDNet (CVPR2020), A Model-driven Deep Neural Network for Single Image Rain Removal:
https://arxiv.org/abs/2005.01333
https://github.com/hongwang01/RCDNet
Reference for convolutional dictionary + proximal unfolding. Its rain-specific
background/rain model is NOT our five-task feature-domain objective.

Known risks: sparse rain survives; real fine detail gets shrunk; dictionary
overfits feature migration; local lambda collapses; conservative step shrinks;
new readout/carrier co-adaptation remains difficult. Existing methods already
use coding/unfolding: this prototype is not sufficient for a novelty claim.
Do not combine more modules/losses before this paired question is answered.
