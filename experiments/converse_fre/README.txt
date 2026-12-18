Converse-Fre V1 — matched direct versus joint inverse feature recovery
===================================================================
Reference: Reverse Convolution and Its Applications to Image Restoration,
ICCV2025. https://arxiv.org/html/2508.09824v1 (scale1 equation7).
Official source inspected: https://github.com/cszn/ConverseNet
This independent TWO-observation adaptation is NOT official reproduction,
nor a claim that five-task gains or semantic structure protection are proven.

Scope
-----
Replace ALL THREE FreRefine cores. Old SpatialGate/ChannelGate are absent.
Preserve original RGB frequency extraction, front guide CAs, tail channel CA,
para1/para2, Star-L2 encoder, existing TKSA, bottleneck RFEM/AFEM and decoder.
This is NOT complete removal of Fre or a change to all backbone attention.

At each scale, L/H guide-CA outputs and current S enter separate nonzero
PW/DW/GELU stems to obtain observations Ol/Oh and prior P. L/H are feature
observations, NOT certified clean bands. Both arms have identical parameters:
  direct:  U = (Kl*Ol + Kh*Oh + lambda*P)/(2+lambda).
  inverse: U solves ||Kl*U-Ol||²+||Kh*U-Oh||²+lambda||U-P||²,
           Fourier U=(conj(Kl)*Ol+conj(Kh)*Oh+lambda*P)
                     /(|Kl|²+|Kh|²+lambda).
  U -> copied old linear proj -> nonlinear FFN -> original tail CA/writeback.
All FFT products use full complex coefficients; solver executes in FP32
during BF16 training. Kernels are per-channel learned5x5, spatially invariant,
and may become signed; there is no per-forward softmax or spatial mask.
lambda=softplus(parameter)+.05, starts1. Circular boundaries, no hidden image
wrap masked as local attention. Tiny feature grids fold kernels correctly.
This is a FEATURE fusion objective, NOT a physical model of all degradations.
Inverse response can amplify noise/ringing; solving this objective does not
prove better texture recovery. Parameter count matches; FLOPs are not claimed
to be exactly matched. The control is NOT original Fre or original AdaIR.

Initialization and bounded migration
-----------------------------------
Start from the native AFEM-best26 combination, never failed Fre weights.
Default server source: ckpt/cross-band-kernel-source-afem-best26.pt.
Local fallback: original AFEM best-balanced-025-0.2854.ckpt path if present.
If absent, pass --init-ckpt with an ACTUAL native AFEM-best26 file. Official
adair5d.ckpt and StarIR-AIO checkpoints are NOT compatible fallback sources.
Every retained tensor outside FreRefine is verified bitwise at initial load.

ONE common direct-arm core-only fit <=512 optimizer updates; kernels stay
exact deltas and lambda stays1. Retained backbone/front/tail/scales frozen.
Best equal-task normalized full-Fre teacher I/O loss on10 fixed train-side
holdout probes selects preparation. Shared fitted floating tensors seed BOTH
arms. At delta kernels direct and inverse have the same function (checked on
five real holdout inputs before training within FP32 tolerances).
THIS DOES NOT MAKE EITHER ARM EQUAL TO THE OLD SOURCE. Full370 pre-update
validation records actual PSNR damage. No mandatory recover-all-tasks gate,
endless fit extension, mixed old/new inference or hidden legacy-gate path.
Teacher-forced fitting does not ensure student-chain equivalence. Calibration
is migration, not a method gain, and starts ONLY when the user runs a command.

Formal training recipe
----------------------
Default direct + inverse,20 epochs EACH (40 arm-epochs), sequential.
All active backbone and retained modules unfrozen. Fresh AdamW per arm;
constant LRs: backbone5e-6; retained frequency1e-5; AFEM/Star adapters5e-5;
new core5e-5. No scheduler, automatic LR tuning, or automatic early stop.
Final RGB L1 ONLY. No FFT/gradient/contrastive/auxiliary teacher training loss.
Reduced training set, scene-grouped10% holdout, seed20261013, five equal task
families, noise25 ONLY.3072 replacement draws per epoch, NOT unique-image
traversal. Patch192, effective batch8 =>384 updates/epoch,7680 per arm.
Local b2xacc4/workers2; server b8xacc1/workers8, BF16 training/FP32 validation.
This version's batch8 VRAM/speed has NOT been benchmarked on RTX4090.

Full initial + every-epoch crop validation, PSNR/SSIM and train-side structure
proxies. Every5epochs compare recent/previous five means and probe10 rain +
10 noise crops. Disable each observation/prior; shuffle guides; set identity
kernels; inverse additionally uses direct_solver at its CURRENT weights.
Counterfactuals are sensitivity tests, not separately trained ablations.
No_low/no_high remove the entire evidence term, including denominator.
No_prior removes regularization and can amplify unstable frequencies.
Track lambda, kernel departure, denominator min and both observation fits.
Background proxies are not semantic clean/rain labels. Public image24/74
are qualitative diagnostics, never checkpoint/mask/parameter selection data.

Commands — USER starts, never run on import
------------------------------------------
Local pair:  bash scripts/run_converse_fre.sh
Server pair: bash scripts/run_converse_fre_server.sh
Proposal only: append --arms inverse (cannot establish inverse vs direct gain).
Preview without creating runs or training: append --dry-run.
Only common fitting + paired/full initial audits: append --prepare-only.
Native epoch-complete resume of one arm: append --arms inverse --resume.
Same tag/recipe/code/source/data required; partial epoch is rerun.
Foreground TQDM + persistent console.log. No original continuation repeated.
Existing result/weight files cannot be overwritten. GPU guard never stops jobs.

Logs: experiment_results/converse_fre/TAG/{direct,inverse}/history.json,
initial_metrics.json, gradient_history.json, five_epoch_report.json,console.log.
Common: experiment_results/converse_fre/TAG/preparation/.
CSV: experiment_logs/TAG-ARM/version_0/metrics.csv.
Weights: experiment_checkpoints/TAG-ARM/{best-macro-*.ckpt,last.ckpt}.
Public test + PNGs: bash scripts/evaluate_converse_fre.sh --ckpt ACTUAL.ckpt
Add --tasks enhance denoise derain dehaze deblur for full five incl611 GoPro;
use --tile-size 256 --tile-overlap 32 --tile-tasks deblur for matched blur tiling.
Interventions: --intervention no_low --levels 1 2 3, or other documented modes.

Interpretation
--------------
Compare same-budget direct/inverse and gains beyond pre-update migration loss.
Check structure error AND degradation residue, then full held-out test sets.
If inverse fails against direct, do not claim mechanism benefit or automatically
add iterations/extra loss. A useful transplant alone is not a new contribution;
joint frequency evidence would need further comparison against known multi-
observation Wiener fusion and other inverse operators for a novelty claim.

Verification performed2026-12-10
------------------------------
20 CPU tests passed: independent circular convolution vs FFT; the inverse
solution's normal equations; consistent-evidence recovery; kernel/evidence/
lambda gradients; odd/tiny grids; FP32/BF16 paired functions; no sample mixing;
real three-scale tiny-carrier forward/backward; strict source/arm contracts;
optimizer coverage and corrected AFEM/Star LRs; recipe/resume/CLI contracts.
All three shell scripts passed bash syntax checks; training/evaluation entry
points import and print help without launching work. No real-data fitting,
training, GPU benchmark or server synchronization was performed. The native
AFEM-best26 source is absent locally at its default paths, so a real pretrained
full-carrier smoke test remains to be performed where that source is present.
