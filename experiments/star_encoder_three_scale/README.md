# Three-scale Star encoder replacement

This is an isolated alternative to the selected L2-only run. Existing experiment
code, signatures, fitting records and weights are unchanged.

The first encoder has four blocks: the last two become StarBlocks. The second
and third encoders have six blocks each: their last two become StarBlocks.
These are **six whole block replacements**, including the Star spatial/frequency
multiplication and filtered GDFN; not six auxiliary paths or six TKSA blocks.
The latent blocks remain original. All three trained soft-band FreModules and
the single `decoder_level1.2.attn` TKSA remain active.

The source is the same complete soft-TKSA epoch40 checkpoint. This version starts
from direct same-block transfer at all six locations. It does not reuse the
selected L2 fitted checkpoint, making the architectural starting point clear.
Joint functional preparation runs through the actual student encoder through
scale3. Only six replacement blocks update; the frozen teacher supplies targets
on **training inputs**. No clean targets are used as fitting targets.

```bash
# Preview without writes or GPU work
bash scripts/run_three_scale_star_encoder.sh --dry-run

# Default: 2048 bounded preparation updates, FP32, no restoration training
bash scripts/run_three_scale_star_encoder.sh

# Prepare if needed, then train if the migration check passes
bash scripts/run_three_scale_star_encoder.sh --phase train

# Explicitly accept best initialization even if the check fails
# (the failed audit remains false; a separate acceptance.json records the choice)
bash scripts/run_three_scale_star_encoder.sh --phase train --accept-initialization

# Full five-task tests, best and last, with restored PNGs; full GoPro611
bash scripts/evaluate_three_scale_star_encoder.sh
# --which best / --which last are supported
```

Formal training: all active backbone parameters trainable; final L1 only;
40 epochs, 3072 samples / 1536 microbatches each; batch2, accumulation4,
patch192, BF16. Five task families equal20%, denoising sigma25 only.
Constant group LRs: backbone2e-6, shared frequency5e-6, designated new filter /
modulation parameters and soft-band/TKSA mixture parameters5e-5. Same grouping
rules as the L2 run; transferred projections retain their existing group.

Each epoch logs FP32 crop trends. Every5 epochs a fixed208-image full-image
training-side holdout selects the best using five-task mean improvement over
official weights. Save balanced best and last only; no automatic LR decrease
or early stopping. Native resume restores optimizer, schedule and sampler epoch.
Interrupted preparation resumes its last128-step checkpoint (uncheckpointed
updates are replayed). Its best is selected by worst task-mean audit delta on
20 fixed heldout crops, not by a benchmark test. Every task mean must be at least
-0.15dB to pass the default gate. The gate is about migration damage, not novelty.

Results: `experiment_results/star_encoder_three_scale/star-three-scale-v1/star/`.
Weights: `experiment_checkpoints/star-three-scale-v1-star-40-seed20261013/`.

Compare the three-scale and L2-only models after matching formal training
settings and accounting for different fitting histories (L2 reused earlier
fitting). A three-scale gain alone would not isolate scope from initialization.
Three-scale GPU fitting/training speed and peak memory must be measured offline.
