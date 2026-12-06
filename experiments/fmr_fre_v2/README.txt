FMR-Fre V2: separate background / signed-observation-residual reconstruction
==========================================================================

Status and scope
----------------
Independent experimental package. V1, its checkpoints, results, and pinned
implementation are unchanged. Three COMPLETE Fre bodies replaced. This is an
FMRNet-inspired five-task adaptation, NOT an official FMRNet reproduction and
NOT evidence that background texture preservation is already solved.

Reference: FMRNet: Image Deraining via Frequency Mutual Revision, AAAI 2024.
Paper: https://ojs.aaai.org/index.php/AAAI/article/view/29186
Official code: https://github.com/kuijiang94/FMRNet/blob/main/FMRNet.py
Inspected upstream raw SHA256:
d51beb8cba9876d08dc9678b615ba3afbbcf5f0da49456c5577f9e97fc607150
Independent implementation; upstream source is not bundled. The upstream
repository did not expose a top-level license when inspected.

Why V2
------
V1 concatenated final B, R, A into one unrestricted feature write. It did not
require separate image reconstruction. Recorded V1 self-attention interventions
barely changed final PSNR; this does NOT identify a unique cause, but motivates
testing whether independent reconstruction duties make mutual revision useful.
V2 changes the reconstruction/optimization contract, not just attention depth.

Architecture at fre1/fre2/fre3
----------------------------
  Current feature S -> Haar(LL,LH,HL,HH) -> shared stem -> B0, R0
  Current LL + LL(resized degraded RGB) -> A0

  Three sequential CRM cells, independently parameterized per scale:
    A -> separate prior fusion/RCAB-D -> R1,B1
    Q=R1, K/V=B1 -> revise B2
    Q=B2, K/V=R1 -> revise R2
    concatenate(R2,A) -> next A

  BACKGROUND: concatenate(B_final,A0-A_final)
      -> norm -> background feature-band readout -> inverse Haar -> U_B
      -> para2*S + para1*U_B -> next decoder stage
      -> training-only RGB readout: Bhat = resized X + RGB_B(U_B)

  RESIDUAL: concatenate(R_final,A_final)
      -> norm -> separate residual feature-band readout -> inverse Haar -> U_D
      -> training-only independent RGB readout: Dhat = RGB_D(U_D)

Only U_B is written to the main restoration path. No direct R concat at the
background readout. R still affects B through mutual revision and low-prior
feedback/complement; this is not complete stream isolation. Auxiliary RGB
heads directly read U_B/U_D, not a new independent RGB restoration network.
Default inference executes neither RGB readout nor the residual feature
readout; removing their EXECUTION does not change final image output. R state
and low-frequency feedback remain part of inference.

Retained carrier and initialization
-----------------------------------
Start from AFEM best26 combination: Star encoder modifications, existing TKSA,
bottleneck RFEM/AFEM, encoder/decoder topology, and trained para1/para2 retained
bitwise. ALL active backbone and adapter parameters unfrozen. No old Fre FFT
guide, FreRefine, or tail channel_cross_agg executes in V2.

Both arms use hidden widths 96/96/48, depth3 at each scale. Channel-gate
reduction is4, RCAB convolution activation GELU, attention GDFN activation
PReLU, aligning those details with inspected official code. Stem/readout
normalization and feature-level adaptation remain deliberate differences.
This is NOT the original continuous10-cell, image-level, deraining-only net.

B/D feature readouts start at zero; RGB readouts are NONZERO. Initial final
network output therefore matches source para2*S at each Fre, NOT the full
source model and NOT identity S. Initial Bhat=X_s, Dhat=0, closure=0; closure
is NOT algebraically forced thereafter. No two serial zero heads; both B/D
feature readouts receive first-step gradients and interior candidates follow.
No teacher fitting or discarded V1 trained weights used. Full370 initial
validation is recorded before any formal update. Recovering initial damage
alone does not count as exceeding the source mechanism.

All-task supervision
--------------------
For each scale, X_s and Y_s use the SAME bilinear resize/align_corners=False.
  final:       L_main = |Yhat-Y|_1
  background:  L_B = mean_s |Bhat_s-Y_s|_1
  residual:    L_D = mean_s |Dhat_s-(X_s-Y_s)|_1
  closure:     L_C = mean_s |Bhat_s+Dhat_s-X_s|_1
  L_aux = .01 L_B + .01 L_D + .005 L_C
  total = L_main + calibrated_scale * L_aux

D is a SIGNED observation residual, not a physically identified rain/noise
layer for every task. No ReLU, sigmoid, clamp or task-label routing on D.
Bhat and Dhat are predicted INDEPENDENTLY. Dhat is NOT defined as X-Bhat, so
closure is not a tautology; these terms are not a renamed final-image L1.
They add optimization constraints on different outputs, NOT new GT data or a
guarantee of unique/semantic latent decomposition. Inference never uses Y.
No additional FFT, gradient, SSIM or contrastive training loss in this round.

Auxiliary gradient budget
-------------------------
Every25 optimizer updates (first microbatch only), autograd.grad probes main
and weighted auxiliary gradients on B/D feature readouts and B/R stem weights
at ALL three scales. D readouts are included for cold-start visibility, even
though those readout parameters are auxiliary-only. At a probe:
  scale = min(1, .2 * ||g_main|| / ||g_aux||)
Scale is held between probes; coefficients are NEVER inflated above defaults.
This caps the CONCATENATED PROBE NORM at sampled steps, NOT every batch,
every shared layer, or each task separately. It is NOT PCGrad or proof of
gradient conflict. Sampled cosine and actual norms/scales are recorded.
The same algorithm/base weights apply in both arms; trajectories/scales may
differ because their gradients differ. No LR change or automatic early stop.
Budget state is saved/restored in native checkpoints without adding non-net
tensor keys that would break public evaluation.

Paired experiments
------------------
self (A): same-candidate Q/K/V replaces direct candidate mutual attention.
mutual (B): cross-candidate Q/K/V and sequential CRM as above.
Both retain the SAME prior feedback, split reconstruction, image heads,
auxiliary objectives, initialization RNG, parameter capacity, sampling and LR.
self is NOT a fully uncoupled model; shared prior still communicates between
candidate paths. These two arms isolate the DIRECT mutual-attention choice.
They do not separately identify the effects of split reconstruction vs aux
supervision; add a no-aux ablation only if mutual provides credible benefit.
No original-AdaIR continuation arm is queued.

Run commands -- USER starts formal training
------------------------------------------
Local (b2 x accumulate4):
  bash scripts/run_fmr_fre_v2.sh
Server /root/Exp RTX4090 (b8 x accumulate1):
  bash scripts/run_fmr_fre_v2_server.sh
Default BOTH arms,30 epochs EACH =60 total arm-epochs, executed sequentially.
To run only the proposal:
  bash scripts/run_fmr_fre_v2_server.sh --arms mutual
Read-only startup check:
  bash scripts/run_fmr_fre_v2_server.sh --dry-run
Exact native complete-epoch resume, selecting only interrupted arm:
  bash scripts/run_fmr_fre_v2_server.sh --arms mutual --resume
CPU real-crop initialization check, no optimizer:
  bash scripts/run_fmr_fre_v2.sh --arms mutual --audit-only
CPU real-crop gradient budget check, NO optimizer/updates:
  bash scripts/run_fmr_fre_v2.sh --arms mutual --audit-only --audit-gradients
Prefer server CUDA for the full-size real gradient audit:
  bash scripts/run_fmr_fre_v2_server.sh --arms mutual --audit-only --audit-gradients --audit-device cuda:0
CPU gradient audit refuses hosts with <4 GiB available RAM before loading
the model. This safety threshold is not a peak-RAM guarantee. In particular,
do not run full-carrier CPU backward alongside other work on a small WSL VM.

Source: ckpt/cross-band-kernel-source-afem-best26.pt on server; local fallback
is the native AFEM best26 checkpoint. Not the V1 final/best trained checkpoint.
REDUCED dataset: 3072 replacement-sampled examples per epoch, five equally
sampled families, noise25 only, patch192, BF16-mixed. Server384 updates/epoch,
11520 updates per arm. Constant LR original backbone5e-6, retained1e-5,
new modules5e-5. Existing optimizer AdamW settings retained for both arms.
Batch8 peak VRAM is not guaranteed until measured for this V2 implementation;
if OOM, choose a NEW tag and b4/accumulate2. No silent runtime batch changes.
Measured 2026-12-05 on server RTX4090: b8/p192/BF16, two disposable synthetic
AdamW updates including gradient probes at both steps: peak allocated4646.92
MiB (4.54GiB), peak reserved5380MiB (5.25GiB). No weight files written.
This passes the synthetic batch8 smoke, not a guarantee of every real-data/
validation peak or a forecast of whole-experiment runtime.

Records and validation
----------------------
Results: experiment_results/fmr_fre_v2/<tag>/<arm>/
  configuration.json, initialization_load.json, initial_metrics.json,
  initial_scale_audit.json, history.json, gradient_history.json,
  aux_gradient_history.json, five_epoch_report.json, console.log,
  complete.json only on normal completion.
Weights: experiment_checkpoints/<tag>-<arm>/best-macro-*.ckpt and last.ckpt.
CSV: experiment_logs/<tag>-<arm>/version_0/ (never shared across arms).

Fixed grouped10% reduced-train holdout370 center crops: noise100/rain20/
haze162/blur40/enhancement48. Final native/source/altered images and metrics
use FP32/no-TF32. Structure derivatives, fixed-region masks and their metrics
also explicitly disable autocast, fixing V1's mixed-metric precision issue.
Reference metric caching never skips evaluating the current candidate.
Every5 epochs: informational 5-vs-5 means and10 rain/10 noise interventions:
self_attention/no_feedback/no_prior/shuffle_prior/off. Off zeros the new
background payload, RETAINING para2*S; not restoration of the old Fre body.
Structure proxies are fixed from input+GT and omit empty structure masks.
They are not semantic labels, not training masks and not proof of layer blame.

Public test, native best/last checkpoint individually:
  bash scripts/evaluate_fmr_fre_v2.sh --ckpt PATH.ckpt --save-images
Full public sets, noise25, ALL611 GoPro images; GoPro tile256/overlap32.
Override --data-root to actual server test path. Compare source with same
padding/cropping/tiling/noise realization. Give interventions separate
--result-name values. Require test metrics plus fixed image24 ROI evidence
of grid preservation WITHOUT increased rain/noise residual before claims.
