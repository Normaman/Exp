Fast native resume: SAME mechanism, SAME batch/update budget

Purpose
  Runtime-only optimization of deformable_band_reparam. Do not edit the
  currently pinned original files/configuration or fake a new training run.
  Batch8, accumulate1,3072 draws and384 updates/epoch remain unchanged.
  All active backbone remains unfrozen; same AdamW groups/moments, constant
  LRs5e-6/1e-5/5e-5, L1, data/split/crops/precision and validation frequency.
  No task weighting, bigger batch, skipped backward or change to sampling.

Optimizations
  Cache only constant anchor coordinates, integer indices and valid-neighbor
  weights; never cache features, predicted offsets or image-dependent fields.
  Bounded geometry cache clears on device conversion. Same FP32 arithmetic
  and reduction order in each spatial row. All native parameter/buffer keys
  unchanged. Mathematical operator and intervention semantics unchanged.
  Reuse the original single SamplingFields call for validation diagnostics;
  eliminate its second condition-network forward, preserving diagnostic keys.
  Row chunks8/16/32/full and checkpoint recomputation at chosen scales tested.
  Larger chunks reduce call overhead; only disabling checkpoint truly removes
  repeated forward computations. Extra VRAM buys less recomputation.

User command (server, AFTER stopping the previous run)
  cd /root/Exp
  bash scripts/resume_deformable_band_reparam_fast_server.sh --total-epochs 30

  --total-epochs30 is the TOTAL limit including completed epochs, NOT30 extra.
  With no limit flag, original limit10 is retained; subsequent fast resumes
  inherit their saved fast total limit. Training limits never change LR.
  The default config is the currently running deformable-reparam-4090-v1 arm.
  Another native run: pass --config ABSOLUTE_PATH_TO_CONFIGURATION_JSON.
  Preview without GPU jobs/writes: append --dry-run.
  Benchmark and choose only, WITHOUT formal training: append --benchmark-only.
  Run directly in terminal, no nohup/pipes; progress and console.log preserved.
  Original project/GPU lock refuses overlap and never stops other processes.

Autotuning on first use
  Load the latest COMPLETE-epoch last.ckpt including model and optimizer
  metadata; verify original immutable code/source/data-list hashes.
  First run a short no-update synthetic forward/backward benchmark at native
  batch8/patch192. Original8-row/checkpoint-all runtime is baseline.
  Candidates: cached8/checkpoint-all,16/checkpoint-all,32/checkpoint-fre3,
  32/no-checkpoint,full-rows/no-checkpoint. All use exactly the same weights.
  Two warmup and three timed batches by default; no optimizer.step occurs.
  Before timing each candidate check FP32 whole-model output AND all active
  gradient errors on a small synthetic input at the trained checkpoint.
  Reserve the memory cost of both FP32 AdamW moments; require another2GiB
  margin beyond peak reserved memory. OOM/failed equality candidates rejected.
  Choose the fastest measured eligible runtime. If none is faster, retain
  the native runtime; no promised speedup, no forced use of a bigger chunk.
  Timing excludes data loading, validation, callbacks and logging: compute
  speedup is NOT a claim of equal end-to-end epoch speedup or faster PSNR gains.
  The full real-data first epoch remains the practical speed/memory check.

Resume guarantees/checks
  No model-only warm start: preserve optimizer moments, step/LR/group state,
  global_step, epoch counter, compact best+last checkpoint policy and primed
  epoch-addressable sampler. Start AFTER the saved epoch, not from epoch0.
  An interrupted unsaved partial epoch is replayed from the last completed
  epoch; it is NOT recovered at the exact minibatch. No original files edited.
  Strict base recipe/source guard stays active; original completed370-crop
  raw-output initialization audit remains valid because mechanism is unchanged.
  Original experiment tag/results/weights stay in place. Selection and fast
  code hashes are additionally pinned in future checkpoints. Do not silently
  edit the selected runtime mid-run; recover missing manifests before resuming.
  Native public-test evaluator remains usable: network weights/buffers and
  the original pinned mechanism source hashes are unchanged. Native evaluation
  uses the mathematically identical original execution path.

Records (inside the EXISTING arm result directory)
  fast_runtime_selection.json: all synthetic timings/equality/memory checks,
    chosen settings, benchmark checkpoint hash, runtime source hashes.
  fast_runtime_load.json and fast_resume_transitions.json: verified restored
    epoch/global-step, total limit and execution settings.
  console.log/history.json/metrics.csv and best+last continue normally.
  Original configuration.json is NOT rewritten to bypass any hash checks.
  A new total limit is explicitly recorded in fast checkpoints/complete.json,
    while original_recipe_epochs remains available as historical provenance.

Verification
  CPU tests check FP32/CPU-BF16 forward and gradients, constant-only cache,
  single-pass diagnostics and every intervention, identical state keys,
  complete-epoch and optimizer guards. Temporary tiny Lightning tests compare
  genuine native optimizer continuation vs optimized continuation at trained
  weights, including AdamW moments, counters, LR, model weights and sampler
  start epoch. Tests are synthetic only, not real dataset training.
  GPU timing must be run on an idle device. No claim that identical real
  training will be bitwise reproducible across changed CUDA reduction order.
