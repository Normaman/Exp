REGIONAL SUBBAND-CHANNEL RECOVERY (BCR), v1 -- experimental, NOT a proven improvement

WHY ANOTHER VERSION
The earlier local_band_transfer_v2 did recover its validation macro: server
fre-replace-v2-unfreeze-all-uniform5e6-v1/version_1 reached +0.0269087 dB at
human epoch61 relative to ITS official reference. Deltas: noise25 +0.004943,
rain -0.100587, haze +0.196151, blur +0.009976, lowlight +0.024060. That run
used another holdout seed/carrier. It does not establish improvement over the
current AFEM source, nor successful rain recovery.

CSA-Fre, by contrast, starts close to AFEM but its attention correction can be
bypassed by a trainable base_fusion. Small intervention effects suggest a weak
learned contribution, NOT a proof that this is its only bottleneck.

WHAT CHANGES
Replace fre1/fre2/fre3 COMPLETELY, not merely one attention block. Keep the AFEM
source carrier (Star encoder/TKSA/bottleneck RFEM+AFEM), the outer encoder and
decoder, and each original para1/para2. Remove original FFT split, front guide
CA, FreRefine and tail channel_cross_agg. No old Fre is retained at inference.

current S -> signed Haar -> LL/LH/HL/HH, each FULL C channels
                              |                     |
                              |                 per-band V projections
                              |                     |
degraded RGB -> aligned Haar -> local descriptor -> Q/K
                              |                     |
                per-region joint band/CHANNEL matrix A
                              |                     |
                              +---- A @ V <---------+
                                       |
                            nonzero per-band readout
                                       |
                                      IWT -> payload
                                       |
                      para2*S + para1*payload -> decoder

The feature-dependent payload path passes A. Readout biases can supply
channel-constant offsets, but there is no image-dependent base_fusion bypass,
zero exchange head, A-A0 weighting, B/R image head or auxiliary routing loss.
Existing outer skip/carrier can still reduce reliance on the payload: logging
and interventions are essential; architectural necessity is not causal proof.

Attention matrix size per head is (4*C/heads) x (4*C/heads). This is NOT
attention between window pixels: it mixes signed subband/channel signals at
aligned positions. Descriptors and values have 3x3 local context. The relation
varies per 8x8 Haar window (roughly16x16 current-feature pixels), NOT per pixel.
Padding is zero in signatures/values and cropped after reconstruction. No
values or statistics mix batch images. There is no window-shift pass; possible
region boundary artifacts must be checked. The backbone still supplies wider
context. No claim that correlation equals clean structure is made.

DIFFERENCE FROM EARLIER ATTEMPTS
local_band_transfer_v2: pointwise gates for12 pairs, restoration residual .05,
retained old FFT/front CA/tail CA.
joint_band_recovery_v2: spatial-token attention on4 bands x window positions,
zero main readouts, skip-only initialization.
AFR: per-region4x4 mixing shared across all channels, small .02 alpha.
CSA: spatial cross-attention on old low/high guides, trainable linear bypass.
BCR: regional joint band/channel matrices, full-C values, nonzero main
readouts, all payload passes aggregation, full Fre feature fitting.
This changes mechanism, not just terminology. Effectiveness is still unknown.

PRIMARY REFERENCES, NOT OFFICIAL REPRODUCTIONS
MWCNN supplies a precedent for wavelet-coordinate processing/reconstruction:
https://openaccess.thecvf.com/content_cvpr_2018_workshops/w13/html/Liu_Multi-Level_Wavelet-CNN_for_CVPR_2018_paper.html
Restormer supplies transposed channel-attention and local Q/K context:
https://openaccess.thecvf.com/content/CVPR2022/html/Zamir_Restormer_Efficient_Transformer_for_High-Resolution_Image_Restoration_CVPR_2022_paper.html
Regional JOINT band/channel use is our adaptation, not either paper's formula,
not proof of novelty, not a mechanism shown to preserve rain-background grids.

INITIALIZATION
Start from the AFEM source, NOT the current CSA checkpoint or a failed FMR.
All non-Fre tensors load bitwise. New full-C value/readout layers are nonzero;
near-diagonal attention starts with active Q/K gradients. This is NOT exact
pretrained Fre equivalence and may still damage initial RGB metrics.
Bounded512 optimizer-update feature fitting per arm: frozen teacher full Fre
input/output tuples; train new cores only, freeze original para1/para2 and
all carrier parameters. Targets are teacher features, NOT GT RGB. Select the
lowest equal-task normalized feature L1 on10 fixed training-side holdout probes
(two/family), including step0. No public tests and no endless PSNR gate.
Then measure all370 fixed validation crops with FP32 before formal updates.
Teacher-forced feature accuracy does NOT guarantee closed-loop RGB accuracy.
An unacceptable initial task regression should be reviewed, not silently
hidden by extra training. --prepare-only performs bounded fitting AND a full
370-crop FP32 RGB audit, saved as preparation/initial_rgb_audit.json; it never
starts formal training. The subsequent formal command reuses the prepared
weights and measures initial RGB again in the trainer's recorded protocol.

MATCHED ABLATION
intra: same network/parameters, channel matrices restricted within each band.
joint: allow cross-band AND cross-channel edges in each local region.
Same source, RNG seed, draws, effective batch, formal updates and fitting LIMIT.
Each arm has its OWN bounded fit. They do NOT have identical initial outputs
or identical selected fit steps; compare recorded initialization and full
curves, not just best validation peaks. No original-model continuation arm.
Within a joint checkpoint, no_cross exactly applies the intra attention mask;
inference interventions are distribution shifts, not a trained-ablation result.

TRAINING
Reduced training dataset, five equiprobable restoration families, noise25 only,
3072 replacement draws/epoch, same grouped10% holdout and seed20261013.
patch192; effective batch8 FIXED; server8x1, local2x4. 384 optimizer updates per
epoch;30 epochs=11520 updates per arm, in addition to bounded preparation.
All active backbone parameters unfrozen. AdamW, constant LRs backbone5e-6,
retained adapters/scales1e-5,new core5e-5. Final RGB L1 ONLY, no FFT/gradient
auxiliary loss. Every5 epochs report recent5 vs previous5; never auto stop or
reduce LR. Save best-macro plus last, not per-task best.

LOCAL COMMANDS (user runs, nothing auto-starts)
bash scripts/run_band_channel_recovery.sh --dry-run
bash scripts/run_band_channel_recovery.sh --prepare-only
bash scripts/run_band_channel_recovery.sh
bash scripts/run_band_channel_recovery.sh --arms intra joint

SERVER COMMANDS after syncing these NEW files
cd /root/Exp
bash scripts/run_band_channel_recovery_server.sh --dry-run
bash scripts/run_band_channel_recovery_server.sh
# Both NEW-module ablations,30 epochs EACH; not original AdaIR:
bash scripts/run_band_channel_recovery_server.sh --arms intra joint
# Exact-recipe native resume from last completed epoch:
bash scripts/run_band_channel_recovery_server.sh --arms joint --resume

Do not overlap the current CSA trainer. The launcher refuses a busy GPU and
does not stop processes. Direct foreground TQDM plus console.log; no nohup.
Recipe/source/list/implementation hashes are pinned. Do not edit a launched
package; use a fresh version/tag for changed settings. Preparation-only can
be followed by the same formal command. Changed counts/LRs require a new tag.

OUTPUTS
experiment_results/band_channel_recovery/<tag>/<arm>/
  preparation/report.json, prepared.pt, initial_metrics.json,
  initial_scale_audit.json, history.json, five_epoch_report.json,
  gradient_history.json, initialization_load.json, console.log
experiment_checkpoints/<tag>-<arm>/{best-macro-*.ckpt,last.ckpt}
experiment_logs/<tag>-<arm>/version_0/metrics.csv

DIAGNOSTICS / ACCEPTANCE
Every5 epochs on10 rain/10noise holdout crops: no_cross (joint only),
identity_attention, uniform_attention, shuffle_attention, no_condition, off.
Measure final PSNR/RMS and FP32 fixed-region structure/residual proxies.
off is para2*S, NOT original Fre or identity. identity_attention retains V
and readouts, but removes all learned relations. no_cross removes only direct
band/channel cross edges, not shared carrier/context. shuffle_attention rolls
relations between windows per image; for one-window inputs it cannot act.
Also log cross-band mass, diagonal mass, regional variation, actual effective
payload/skip RMS and learned para scales. If restored images remain insensitive
to no_cross/identity/shuffle, do not claim the mechanism works from a small
macro gain. Rain24 fixed ROI still needs visual and quantitative confirmation.

PUBLIC TEST (FP32, full LOL15/BSD68sigma25-68/Rain100L100, restored PNGs)
bash scripts/evaluate_band_channel_recovery.sh --ckpt PATH.ckpt
bash scripts/evaluate_band_channel_recovery.sh --ckpt PATH.ckpt --intervention no_cross
Use distinct --result-name for native/interventions, and explicit --tasks plus
deblur tiling options to extend to all five tasks; this wrapper defaults only
the three main diagnostic tasks. Validation crops are NOT public-test scores.
