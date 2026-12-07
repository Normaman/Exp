Progressive takeover of three complete Fre replacements
=======================================================

Purpose
-------
This changes MIGRATION/TRAINING, not the restoration operator. The inference
model is exactly experiments.directional_band_recovery.model.AdaIR. It still
replaces all three COMPLETE Fre chains. No FFT guide CA, FreRefine, tail CA,
new RGB branch, expert, or additional permanent inference path is restored.
The DAWN-inspired directional operator is unchanged. Its efficacy is NOT
established by these execution tests or by successful teacher fitting.

Why another transfer protocol
-----------------------------
The direct study fits each new Fre independently on teacher-generated inputs,
then switches all three at once. In a complete student chain, later Fre modules
receive outputs influenced by earlier new modules. This study addresses that
distribution change; it does not assert this is the only cause of regression.

Protocol (default 30 NEW formal epochs, NOT 30+5)
------------------------------------------------
1. Reuse the EXACT completed PRE-training prepared.pt from the direct study,
   explicitly via --prepared-from; alternatively perform the unchanged bounded
   <=512-update fitting per arm. Never import a trained best/last checkpoint as
   the matched preparation. Fitting-only checkpoints contain no formal AdamW.
2. During the first five formal epochs, run each new Fre on the actual current
   student input. Temporarily evaluate the frozen source Fre on that SAME
   input. Return (1-lambda)*old + lambda*new. Lambda increases from0.1 to1 by
   optimizer update. It is not learned or selected using validation metrics.
3. During those same epochs, add normalized full-Fre output L1 against a
   detached old-module target. Coefficient decreases linearly from0.01 to0.
   This is interface matching, NOT a second copy of the final image L1.
4. From epoch6 through30, execute the PURE new student with final RGB L1 only.
   The old path is not computed. It is never serialized in student weights.

Important gradient detail: teacher PARAMETERS are frozen, but the old path's
dependence on its input is not detached in the mixed forward. Otherwise small
lambda would unnecessarily attenuate encoder/backbone gradients. Only the
feature target is detached. A first-batch-per-epoch diagnostic measures the
weighted auxiliary/main gradient norm ratio on fre1/fre3 output weights. This
is NOT an all-layer/every-update bound and does not automatically change LR.

Same all-active-backbone unfreezing, AdamW and constant LR as the direct run:
backbone5e-6, retained adapters1e-5, new recovery5e-5; no automatic LR decay or
early stop. Five equal sampled task families, noise sigma25 only, patch192,
3072 replacement draws/epoch. Effective batch8 =>384 updates/epoch;30epochs
=>11520 formal updates. Temporary old computations add cost for the first
five epochs, so equal updates do NOT mean equal wall time/FLOPs.

Validation and selection
-------------------------
Every epoch, ALL fixed grouped training-holdout crops are evaluated on the
PURE new path, including the first five transition epochs. Only this metric,
val_macro_delta_psnr, selects best-pure-*.ckpt. During transition, also evaluate
the mixed path on the same crops and record it separately. After lambda1,
mixed==pure by construction; do not run a duplicate forward. No public test
GT, task ID at inference, or GT brightness correction is used. Crop validation
numbers are not public-test PSNR. Mixed-path improvements cannot demonstrate
that the new operator works independently.

Server launch (after syncing these new files)
---------------------------------------------
cd /root/Exp
bash scripts/run_directional_band_takeover_server.sh \
  --prepared-from experiment_results/directional_band_recovery/directional-band-4090-v1/directional/preparation/prepared.pt

Default: directional arm ONLY, batch8/accumulation1/workers8,30formal epochs.
The source preparation's configuration, digest, source weights, arm, seed,
data lists, fitting recipe and implementation are checked before reuse.
The old experiment is read only. If no --prepared-from is supplied, fitting
is performed independently under the new tag, with the same512-update cap.

Resume THIS study after a saved completed epoch, retaining optimizer/schedule:
bash scripts/run_directional_band_takeover_server.sh \
  --prepared-from experiment_results/directional_band_recovery/directional-band-4090-v1/directional/preparation/prepared.pt \
  --resume

Do not resume a direct-switch trained last.ckpt into this study. Changing the
transfer program requires a new experiment; no old run is overwritten or
stopped. The launcher rejects an occupied GPU. No training starts on import.

Local launch (batch2 x accumulation4, workers2):
bash scripts/run_directional_band_takeover.sh --init-ckpt /actual/native/AFEM-source.ckpt

That source must be the native RFEM+AFEM combination, not official AdaIR or a
failed Fre replacement. The local machine may not contain the source export;
the launcher fails clearly rather than falling back to another model.

Public tests; pure new path, no teacher construction
----------------------------------------------------
bash scripts/evaluate_directional_band_takeover.sh --ckpt /actual/best-pure.ckpt

Default: complete LOL15 / BSD68sigma25-68 / Rain100L100, saved images. For all
five tasks including complete GoPro611:
bash scripts/evaluate_directional_band_takeover.sh --ckpt /actual/best-pure.ckpt \
  --tasks enhance denoise derain dehaze deblur \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1

Artifacts
----------
experiment_results/directional_band_takeover/directional-takeover-4090-v1/directional/
  configuration.json, preparation/report.json, preparation/prepared.pt
  initial_metrics.json              PURE new, before formal updates
  initial_transfer_metrics.json     mixed-path initial audit
  history.json                      pure tasks + separate takeover.mixed_tasks
  transfer_gradient_probe.json      sparse auxiliary/main gradient diagnostic
  five_epoch_report.json            pure-path 5-epoch window means
  console.log, complete.json
experiment_checkpoints/directional-takeover-4090-v1-directional/
  best-pure-*.ckpt, last.ckpt
experiment_logs/directional-takeover-4090-v1-directional/version_0/metrics.csv

Comparison
-----------
Compare direct-switch vs takeover from EXACT same prepared tensors, same
sampling seed/draws, optimizer updates and LR. This tests the transfer package
(ramp + temporary feature constraint), not the two components separately.
To isolate those, later compare ramp with --feature-weight 0 versus ramp plus
feature constraint. Do not infer
directional interaction efficacy from transfer recovery alone: the matched
plain operator and pure-path interventions are still required for that claim.

Local verification (2026-12-07; not a performance result)
--------------------------------------------------------
57 CPU tests passed across the direct study, takeover and prior runtime
regression suites. Checks include lambda0 teacher equivalence, lambda1 exact
native behavior/no old computation, actual student-input targets, old-parameter
freezing with input gradients retained, hook cleanup, exact prepared-tensor
reuse, native-only selection and completed-epoch AdamW/schedule continuation.
The full34,048,023-parameter default student also passed a synthetic32x40 CPU
BF16 forward/backward with all active gradients finite. Bash syntax and Python
compilation passed. No real-source GPU training, restoration-quality claim,
4090 peak-memory benchmark, server sync or formal training was performed.
