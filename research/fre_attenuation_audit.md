# Seven-configuration Fre attenuation diagnostic

Run `bash scripts/run_fre_attenuation_audit.sh`. This performs inference only,
never fitting, optimizer updates, or checkpoint writes. The default checkpoint
is the L2-Star epoch25 source used by the unified frequency-loss study:
`best-balanced-024-0.2319.ckpt` (not the official AdaIR or an FFT/FFL-trained model).

There are seven configurations: native, and each of fre1/fre2/fre3 individually
attenuated to alpha0.75/0.5. Interpolation is against the SECOND Fre argument,
the native decoder feature: y + alpha*(Fre(x,y)-y). It includes the whole Fre
output, including both learned scales. No attention, gate or parameter is zeroed.

Twenty sigma25 and twenty rainy images are selected deterministically from the
same scene-disjoint training-side validation split. This is exploratory model
selection data, not independent test. Full cropped-to-multiple16 images are
processed in FP32 without tiling, resizing, autocast or TF32. Denoising uses the
same whole-image seed0 noise routine as the Star full-image validation.

Metrics are computed directly from float tensors, not the saved visualization
PNGs. The same final-output [0,1] clamp is used for all configurations. Fixed
input/GT masks use GT gradient quantiles (top25% texture, bottom25% flat), with
rain near-clean structure requiring all3x3 input/GT differences <=2/255. Rain
affected pixels use >4/255 input/GT difference; this is a proxy, not a semantic
rain label. Near-clean preservation is NOT claimed for Gaussian-noise images;
GT-defined texture and flat errors are used instead.

Per-image PSNR/SSIM, gradient-L1 descriptor error, RGB/gradient MSE, mask sizes,
and native/input paired differences are saved after every image. A residual
projection coefficient is diagnostic only, not an isolated artifact metric.
The first two images of each task also save full images and a fixed96x96 ROI
chosen using only GT/input mask coverage, before seeing model outputs. The
illustrations are examples, not a manually curated structure-rich population.

Outputs: `experiment_results/fre_attenuation_audit/star25-rain20-noise25-20-v1/`.
`manifest.json` records exact checkpoint/data hashes and protocol. `progress.json`
and CSV/JSON summaries update after each image; matching reruns resume. A timing
probe can use `--max-new-images 2`, then rerun without it to finish. Alpha1 exact
identity is checked on the first image. Checkpoint hash, tensor version counters,
and absence of parameter gradients are checked at the end of each invocation.

Interpretation: lower structure error alone is insufficient. Check whole-image
PSNR, flat/affected-region error, and per-image tradeoffs together. Any apparent
winner is an inference sensitivity clue, not proof of a faulty module or a fair
comparison of trained architectures. Bootstrap intervals are exploratory and
do not correct for comparing six interventions.
