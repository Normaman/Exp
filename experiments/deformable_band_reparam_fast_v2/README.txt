Corrected runtime-only resume (V2). No network / loss / LR / batch changes.

After pausing the old run at a COMPLETED epoch, on the server:
  cd /root/Exp
  bash scripts/resume_deformable_band_reparam_fast_v2_server.sh --total-epochs 30

TOTAL30 includes already completed epochs. With no flag, inherit the saved
limit (currently30); no extra30 is added. Foreground progress + console.log.
--dry-run checks recipe/checkpoint on CPU, no writes or GPU work.
--benchmark-only runs temporary GPU probe updates ONLY; no formal training.
The launcher refuses occupied GPU/project lock; it never stops another run.

Why V2
  V1 synthetic benchmark used different deterministic settings than formal
  training, omitted AdamW.step, and selected a 0.1% timing difference.
  Existing V1 records/code remain UNCHANGED for checkpoint provenance.

Corrected measurement
  Same deterministic='warn'/CUBLAS policy, no TF32, bf16 training/FP32 L1,
  restored optimizer, actual dataset crops and epoch-addressed sampler.
  Two warmup + five timed FULL updates, two paired rounds with alternating
  native/candidate order. Each block restores identical model AND AdamW
  state; temporary updates are discarded and never written to last.ckpt.
  Cached8/all-checkpoint,16/all,32/fre3,32/none candidates; no full-row bet.
  FP32 output/active-gradient equivalence checked before timing each option.
  Require >=5% gain in EVERY paired round AND2GiB peak-reserved VRAM margin.
  Near1% ties prefer lower memory. Otherwise NATIVE execution is selected.
  No speedup promised. Measurement includes H2D/fwd/loss/backward/step,
  NOT disk I/O/validation/callbacks/logging; assess real epoch time afterward.
  The benchmark is a separate process which exits before training begins:
  the CPU launcher cannot retain the previous extra CUDA model/context.

Continuation
  Batch8 x accumulate1,3072 draws,384updates/epoch, same five-task sampling,
  L1, AdamW moments/steps, constant5e-6/1e-5/5e-5 and epoch sampler preserved.
  Original source/base recipe/code guards are NOT bypassed or rewritten.
  Explicit migration accepts native or intact V1 checkpoints; future V2
  checkpoints pin V2 and reused V1 runtime code. Old V1 launcher then rejects
  them, avoiding a silent downgrade. Native public-test evaluation still works.
  An interrupted UNSAVED partial epoch is replayed from last completed epoch;
  this is not an exact minibatch resume or a promise of bitwise CUDA identity.
  No weights/results deleted; original best+last and history retained.

New records under existing result directory
  fast_runtime_selection_v2.json: paired timings/flags/equality/memory,
    selected configuration or null (=native), checkpoint/code hashes.
  fast_benchmark_v2.log: real-time temporary measurement log.
  fast_runtime_v2_load.json, fast_resume_v2_transitions.json: resume checks.
  console.log/history.json/metrics.csv continue at the same experiment paths.

Verification must distinguish CPU tests from actual idle4090 timing. Do not
claim a measured speedup before an idle GPU benchmark has completed.
