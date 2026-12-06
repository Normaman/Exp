Split-band recovery: center-preserving intra recovery + cross-band compensation
==============================================================================

Purpose and limits
------------------
The preceding target_band_differential experiment found useful local learned
kernels but weak isolated cross-band benefit, and an LL-only local-mean readout
that helped noise while hurting sampled rain crops. Those are intervention
clues, not proof of a unique cause, task-gradient conflict or texture protection.

This version completely replaces fre1/fre2/fre3 on the SAME AFEM-best26 carrier.
Star encoder/TKSA/bottleneck RFEM+AFEM and the outer encoder/decoder remain.
There is no old Fre FFT guide CA, FreRefine, terminal channel_cross_agg, expert,
RGB restoration branch or separate LL DC head. Other carrier blocks may still
use FFT; this is NOT a claim that the entire network has no FFT.

Operator
--------
1. Haar analysis of current feature S -> signed feature bands LL/LH/HL/HH.
2. Shared 5x5 local matching stem, band-specific Q/K/V projections.
3. Intra recovery, each band independently:
   I_t(p) = V_t(p) + sum_delta a_t(p,delta)[V_t(p+delta)-V_t(p)].
   Eight valid off-center neighbors, signed tanh weights / sum(abs(weights)).
   The explicit center keeps access to locally constant Haar coefficients;
   these may encode regular high-frequency texture. It does NOT guarantee
   preserving true structure: the learned projection may still change it.
4. Independent cross projections and normalization, three OTHER source bands:
   C_t(p) = sigma_t(p) sum_{s!=t,delta} b_ts(p,delta)
                [U_s(p+delta)-U_s(p)] / sigma_s(p).
   Same eight offsets; target/source calibration is detached local variance,
   epsilon 1e-3. Matching and values keep their gradients. No global cutoff.
5. Separate full-channel intra/cross output projections, sum in each target
   band, inverse Haar, original para1*payload + para2*S writeback.
   Thus kernels, normalization budgets and output readouts do NOT compete.
   LL is handled by the same center-preserving intra rule as detail bands;
   there is no dc_head and no requirement to identify task labels at inference.

Matching Q/K widths 192/96/48 and V widths 384/192/96 at the three Fre scales.
The source-to-target transform is factorized, not sixteen independent networks.
This remains a hypothesis-driven module; no performance/novelty claim yet.
Full model parameter counts: intra 28,380,439; local/joint 30,316,999.

Arms and causal comparisons
--------------------------
intra: only intra recovery, no dormant cross parameters.
joint: intra recovery + cross compensation (default, 30 epochs).
local: same parameter shapes/count as joint, but all three source slots read
       the target's own band. No information from another band is available.

intra -> joint answers whether the second path helps, but changes capacity.
local -> joint is the same-capacity/source-access control. The repeated local
slots are less diverse, so equality of parameter count is NOT equality of
effective expressivity. Do not claim a fair compute/capacity proof from a
single comparison. Also inspect no_cross/shuffle_cross/uniform_cross on joint.

Construction consumes the SAME RNG draws before pruning intra's cross parts.
All shared initial parameters (also subsequent Fre stages), source non-Fre
weights and para1/para2 are matched across arms. Each output head starts at
zero, without a multiplicative zero gate; Q/K/V begin learning after heads
open. Initial output is source para2*S (same migration starting output as the
preceding experiments), NOT the complete original AFEM output. No fitting.
Native resume ONLY accepts matching arm, version, recipe and complete epoch.
This is a NEW experiment, NOT a resume from a prior replacement checkpoint.

Launch explicitly; this package never starts training on import
---------------------------------------------------------------
Server, joint only:
  cd /root/Exp
  bash scripts/run_split_band_recovery_server.sh --dry-run
  bash scripts/run_split_band_recovery_server.sh

Two-arm ablation, sequentially 30 epochs EACH (60 total arm-epochs):
  bash scripts/run_split_band_recovery_server.sh --arms intra joint

Full capacity control, 30 epochs EACH (90 total arm-epochs):
  bash scripts/run_split_band_recovery_server.sh --arms intra local joint

Local: bash scripts/run_split_band_recovery.sh
The same --arms options are available. No original AdaIR continuation is queued.
For later controls, select only the new arm; completed arms are not overwritten.
For interrupted native joint training:
  bash scripts/run_split_band_recovery_server.sh --arms joint --resume
Do not change the immutable recipe (including epoch cap) during native resume.

Training and logging
--------------------
AFEM-best26 source, reduced training dataset, 30 epochs per selected arm.
3072 sampled patches/epoch; patch192; effective batch8; 384 updates/epoch,
11520 updates/arm. Server batch8/accum1/workers8; local batch2/accum4/workers2.
All active backbone unfrozen; constant LR backbone5e-6/retained1e-5/new5e-5.
Five equiprobable families, denoise sigma25 only; L1 only, no added FFT loss.
Same grouped 10% holdout, 370 fixed validation crops. These are NOT public
test scores. Public test data are not used for model selection or updates.
Full pre-update validation and amplitude sanity guard; no teacher fitting.
Every five epochs: informational two-window trend and fixed 10 rain/10 noise
crop interventions. No automatic LR decay/metric early-stop. Nonfinite loss,
missing/nonfinite gradients or catastrophic raw output raises an error.

The foreground terminal progress is also recorded in console.log. Run in an
interactive terminal, not via nohup/pipe. Another active GPU job blocks launch;
the launcher never stops it. Use tmux for disconnect-safe interactive work.

Results:
  experiment_results/split_band_recovery/<tag>/<arm>/
    configuration.json, console.log, history.json, initial_metrics.json,
    initial_scale_audit.json, initialization_load.json, gradient_history.json,
    five_epoch_report.json, complete.json (only when all epochs finish).
Weights: experiment_checkpoints/<tag>-<arm>/best-macro-*.ckpt and last.ckpt.
Diagnostics record actual per-path para1-weighted writeback RMS as well as
intra/cross LL/detail update RMS. RMS terms are not additive energy shares.

Interventions: no_cross, no_intra, uniform_intra, uniform_cross, shuffle_cross,
positive_cross, no_calibration, no_center, no_ll_intra, off. Each can be limited
to a single Fre scale at public evaluation. Some are identity interventions
for intra-only and should not be interpreted as a malfunction.

Full public test, sigma25, images saved (replace data path as needed):
  python -m experiments.split_band_recovery.evaluate \
    --ckpt experiment_checkpoints/split-band-recovery-4090-v1-joint/last.ckpt \
    --data-root /actual/test/directory --tasks enhance denoise derain dehaze deblur \
    --denoise-sigmas 25 --max-images 0 --save-images \
    --output-root experiment_results/split_band_recovery/public_test \
    --result-name joint-last-full --tile-size 256 --tile-overlap 32 \
    --tile-tasks deblur --tile-batch-size 1
For best, pass the exact best-macro filename; for a diagnostic add for example
--intervention no_cross --levels 3 and use a different --result-name.
Tiled and full-frame GoPro are different inference protocols; compare only
with baselines evaluated with the SAME protocol and noise seed.

Memory is not certified by parameter count or old V2 measurements. The new
joint operator has two full-channel paths. Batch8/patch192 must be measured
on an idle 4090 before a claim of safety. If necessary, before starting a
fresh run choose --batch-size 4 --accumulate-grad-batches 2 and a fresh tag.
The effective batch and number of updates remain the same, but floating-point
and stochastic execution are not guaranteed to be bitwise identical.

Implementation checks
---------------------
Tests cover odd/tiny sizes, batch2, signed masks, CPU BF16 backward, first/second
gradient flow, matched common parameters and exact initial outputs, strict
native reload, local-source isolation, constant high-band coefficients, raw
amplitude guard and actual per-path scaled writeback metrics.
Real AFEM source weights loaded strictly; five real validation crops have
finite initial outputs, matching the previous skip-only migration starting
output. This is NOT trained improvement. The full 370-crop initial check runs
when the user starts formal training. A busy GPU is not used for benchmarking.
