CSA-Fre v1: shared/local spatial cross-frequency relations
=========================================================

Status: independent experimental package, NOT a proven improvement and NOT an
official Concertormer reproduction. No training is launched when imported.
Historical FMR/FMRv2 and other code/checkpoints are not modified.

Reference: Efficient Concertormer for Image Deblurring and Beyond, ICCV2025.
Project https://setsunil.github.io/CSA/
Code https://github.com/setsunil/Concertormer
This independently implements an adaptation of the relation decomposition,
not the complete CSA/gdMLP/CDC architecture or its pretrained weights.

Replacement boundary -- at ALL THREE scales
------------------------------------------
AFEM best26 carrier retains its trained Star encoder, decoder TKSA, bottleneck
RFEM/AFEM, and ALL non-FreRefine tensors bitwise at source loading.

RGB -> existing soft FFT guide -> existing low/high guide cross-attentions
    -> NEW SpatialCrossBandRefine(low,high,current)
    -> existing channel_cross_agg(current,aggregate)
    -> original para1*attention_output + para2*current

Only fre1/fre2/fre3.frequency_refine is replaced. The previous global low->high
channel gate, high->low spatial gate and old proj are NOT called or retained
as another path. New modules replace this entire interaction body, not just
one attention block. Unlike FMRv2, front guide and tail writeback attention
are not discarded. No Haar/B-R image decomposition/expert module/RGB branch
or auxiliary image loss is introduced.

low/high are learned guidance-extracted features, NOT pure clean/rain bands.
Current features contribute Q/K descriptors. Values come from the opposite
frequency feature branch. Two directions run in parallel, not sequential CRM.

Matched arms
------------
window: ordinary per-window spatial cross-attention for all heads.
decomposed: first half of4 heads use the spatial relation averaged across
windows of the SAME IMAGE; last half use each window's departure from that
mean. There is NO scalar alpha blending two outputs/logits.

Q/K/V/projections, capacity, seeds, and common initial weights are identical.
Window size4 on each feature scale. Q/K/V hidden widths64/64/48. A local3x3
matching convolution supplies neighborhood context; no shifted window pass.
Padding positions are excluded from attention keys and shared-mean statistics.
Shared relations are NOT nonlocal value retrieval. Actual values remain in
their window. This does NOT prove reliable clean structure extraction or
make directional patterns synonymous with background. Rain can be coherent.

Base fusion retains full low/high/current channels through a linear3C->C
projection; attention is an additive correction with one zero output head.
There is no narrow joint4-band stem before the base path. Initial zero
attention means upstream Q/K/V receive zero (not missing) gradients on the
first update and open after the readout updates. No second zero gamma.

Common calibration, not method gain
---------------------------------
Default <=512 optimizer updates, controlled by --fit-updates, separate from
formal epochs. Only the linear base_fusion weights/biases are fitted to OLD
FreRefine input/output tuples captured from the fixed AFEM teacher. Teacher
current/low/high are used, so this is teacher-forced I/O calibration; it does
not guarantee closed-loop final-image equivalence. No GT image is used as a
fitting target. Ten fixed training-side heldout probes (two/task) select the
lowest equal-task normalized feature L1 every128 steps. No public test data.

Attention readouts remain EXACTLY ZERO throughout calibration. Both arms
load the same prepared window-arm tensors, changing only the versioned arm
marker. Initial final predictions therefore match BETWEEN arms, not the old
source. Formal training ALWAYS records full370 FP32 initial RGB results and
an unclamped amplitude safety check. Initial PSNR damage is not hidden.
There is no endless fitting gate or automatic extension. Recovering source
performance is not a positive mechanism gain. --fit-updates0 skips fitting.

Formal optimization / budget
---------------------------
Default30 epochs,3072 replacement draws/epoch, effective batch8 REQUIRED:
server microbatch8 x accumulate1; local2 x4. Thus384 updates/epoch,11520 per
arm. Do not fill VRAM by silently changing to32. Five task families equally
sampled, noise25 only, same grouped10% reduced-train validation370 crops.
Fixed per-draw seeds make crops/noise independent of arm and worker ordering.
All ACTIVE encoder/decoder/frequency/AFEM parameters unfrozen. Unused legacy
conv/score_gen/rate_conv remain frozen ONLY for checkpoint compatibility.
Constant AdamW LRs5e-6 backbone/1e-5 retained/5e-5 interaction, wd.01.
Final RGB L1 ONLY. No frequency/gradient/closure/auxiliary B-R losses.
No automatic early stop or LR decay. Five-epoch informational trend reports.
Best-macro + last only, no per-task checkpoint proliferation.

TQDM is explicit, not automatic Rich selection. Run in the foreground; a
PTY transcript is appended to console.log while preserving terminal output.
Never launches a background trainer, kills jobs or changes other runs.
Exact native resume restores optimizer/counters and verifies code/source/
lists/prepared weights. Recipe changes require a new tag; do not edit pinned
model code while a run is active. Resume never silently repeats calibration.

Commands -- USER starts training
-------------------------------
Local proposal only:
  bash scripts/run_csa_fre.sh
Server proposal only:
  bash scripts/run_csa_fre_server.sh
Explicit matched pair,30 epochs EACH (60 total arm-epochs):
  bash scripts/run_csa_fre_server.sh --arms window decomposed
Preparation only, no formal training:
  bash scripts/run_csa_fre_server.sh --prepare-only
Dry-run, no files/processes:
  bash scripts/run_csa_fre_server.sh --dry-run
Same-recipe native resume of one selected arm:
  bash scripts/run_csa_fre_server.sh --arms decomposed --resume
Public testing (default full LOL15/BSD68sigma25-68/Rain100L100; PNGs saved):
  bash scripts/evaluate_csa_fre.sh --ckpt PATH_TO_NATIVE.ckpt
Optional interventions: --intervention no_shared / no_local / shuffle_local /
window_attention / no_cross / off. Default --levels 1 2 3. Additional tasks
via --tasks; full GoPro can use --tile-size 256 --tile-overlap 32
--tile-tasks deblur.

Intervention semantics and evidence limits
-----------------------------------------
off: zero attention correction, KEEP calibrated base fusion, guide and tail.
no_shared/no_local: zero corresponding head outputs; proposal only semantics.
shuffle_local: shift local-departure relation tensors across windows while
keeping values and query/key padding masks at their original positions.
no_cross: use same-band values, KEEP cross-band Q/K relationships; this does
NOT remove all cross-frequency dependence. window_attention: all heads use
ordinary window logits, not an untrained model/old FreRefine restoration.
No intervention restores the source model. Distribution-shifting inference
interventions are sensitivity evidence, NOT formal training ablations.

Every5 epochs audit10rain/10noise crops. All native/altered region masks and
gradient-error proxies use explicit FP32, avoiding the old FMRv1 metric bug.
Track native restored PSNR/SSIM, texture proxy error and flat-region residue.
Public image24/74 are diagnostic illustrations, never fitting/model-selection
targets. No guarantee of texture preservation or scientific novelty is made.

Locations
---------
experiment_results/csa_fre/<tag>/preparation/{prepared.pt,report.json}
experiment_results/csa_fre/<tag>/<arm>/{configuration.json,console.log,
  initialization_load.json,initial_metrics.json,initial_scale_audit.json,
  history.json,gradient_history.json,five_epoch_report.json,complete.json}
experiment_checkpoints/<tag>-<arm>/{best-macro-*.ckpt,last.ckpt}
experiment_logs/<tag>-<arm>/version_0/
