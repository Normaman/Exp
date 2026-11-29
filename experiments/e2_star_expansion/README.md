# Selected E2 Star encoder expansion

Offline-only suite. Creating or previewing these scripts does not start training.
This is an architectural scope/attribution experiment, not an established new
method or a claimed reproduction of the complete StarIR network.

## Common starting point

Default donor:
`experiment_checkpoints/star-transfer-selected-v1-l2_joint-40-seed20261013/best-balanced-024-0.2319.ckpt`

This donor completed 25 local epochs after a sampler offset of 40. New formal
training therefore starts at sampler epoch 65, not 25 or 0. Its two existing E2
StarBlocks (`encoder_level2.4` and `.5`) are copied exactly in all arms.
The donor is trained AdaIR with adapted Star blocks, NOT official StarIR weights.

| Arm | E2 blocks 0–3 | E2 blocks 4–5 | Initialization |
| --- | --- | --- | --- |
| full | Complete StarBlocks | Existing trained StarBlocks | Q/V, norms and GDFN transferred; bounded joint feature fitting |
| dffn | Original MDTA + filtered GDFN | Existing trained StarBlocks | Zero-initialized FFT correction; exact donor function |

Default training and evaluation queues contain **only `full` and `dffn`**.
No baseline continuation or original AdaIR training is scheduled. The optional
`baseline` loader remains available for checkpoint compatibility and unit tests;
it is not selected unless explicitly requested with `--arms baseline`.

E1, E3, latent, decoder, original FreRefine, three trained soft masks and the
single existing decoder TKSA are preserved at initialization. Formal training
unfreezes all active parameters. Only unused Fre checkpoint-compatibility tensors
remain frozen. There is no additional encoder branch or inference-time teacher.

The DFFN arm uses the existing StarIR-inspired `FilterFeedForward` adapter: the
old GDFN output plus a learned 8×8 window FFT correction. It is not a direct copy
of every official StarIR DFFN hyperparameter. The full arm uses the already
validated StarBlock adapter, not MDTA with a renamed attention operation.

## Run offline

Preview commands without writes, fitting, inference or training:

```bash
bash scripts/run_e2_star_expansion.sh --dry-run
```

Run the two modified arms sequentially; rerunning the same command resumes supported
completed-epoch checkpoints:

```bash
bash scripts/run_e2_star_expansion.sh
```

Run a selected arm:

```bash
bash scripts/run_e2_star_expansion.sh --arms dffn
```

Defaults: 40 **additional** epochs, 3,072 sampled patches / 1,536 microbatches /
384 optimizer updates per epoch, batch 2 × accumulation 4, patch 192, BF16 mixed,
2 workers, seed 20261013. Reduced dataset, five equal-probability tasks, denoising
sigma 25 only. Sampling does not guarantee every source image is visited in
every epoch. Loss: final L1 only.

Constant group learning rates:

| Group | LR |
| --- | --- |
| frequency_shared | 5e-6 |
| new_modules | 5e-5 |
| main_backbone | 2e-6 |

These preserve the previous optimizer grouping: `new_modules` also includes
existing soft-band/TKSA/Star adapter parameters, not just this experiment's new
four blocks. Formal branch starts use fresh AdamW states; subsequent native
resume restores moments, scheduler and deterministic sampler position.
No automatic early stopping or LR decay is added. Nonfinite gradients fail
before an optimizer update.

## Preparation and fairness

Only `full` needs fitting: at most 1,024 extra updates, audit every 128, fit LR
1e-4, FP32 by default. Only its four new blocks are trainable during fitting;
teacher encoder features come from training images. Existing E2 tail blocks and
the rest of the backbone stay frozen during preparation. Joint student features
are matched at all six E2 block outputs. The two tail-block losses measure
propagation through the actual frozen tail, not a second teacher branch.

The selected fitting snapshot maximizes the worst task-mean PSNR delta on a
small fixed training-side validation probe (4 crops per task by default). The
default migration gate is at most 0.15 dB task-mean regression. This small audit
is an initialization sanity check, NOT evidence of improved restoration.
It is not necessary to reproduce the donor exactly, and fitting is not extended
indefinitely. `baseline` and `dffn` perform zero fitting updates.

Preparation-only command:

```bash
bash scripts/run_e2_star_expansion.sh --arms full --phase prepare
```

A failed gate retains the selected checkpoint and failed report; formal training
does not start. After inspecting its actual per-task damage, accepting that
specific initialization is an explicit choice:

```bash
bash scripts/run_e2_star_expansion.sh --arms full --accept-initialization
```

Acceptance is saved separately and never changes `passed=false` into a pass.
Interrupted fitting resumes its last saved check interval. Rolling fitting
states contain only the replacement tensors, Adam state and random states,
avoiding multiple complete backbone copies. Uncheckpointed fitting work may be
replayed. The `full` arm has extra preparation compute; report it separately
from the identical formal training budget. A gain alone is not sufficient to
attribute effects specifically to one internal Star component.

## Validation and testing

Every epoch reports fixed 370 crop validation cases and PSNR/SSIM. Every five
epochs reports trend windows and separate FP32 full-image validation on 208 fixed
training-side heldout images (noise 100, rain 20, haze 32, blur 8, low light 48).
Best selection is the equal five-task PSNR mean delta versus the fixed official
AdaIR reference. It also reports deltas versus the selected Star donor. Crop
metrics are trends only and do not select best. No test benchmark selects weights.
Only one balanced-best and one last checkpoint are retained per arm.

Test both best and last, save PNG outputs, full GoPro (not 100-image sampling):

```bash
bash scripts/evaluate_e2_star_expansion.sh
```

If training arguments were changed, provide the same tag, epochs and other
recipe arguments when evaluating. A changed signed recipe needs a new tag.
Testing order: low light, noise sigma25, rain, haze, blur; GoPro uses 256 tiles,
overlap 32, tile batch 1, as in the previous fixed evaluation protocol.

Outputs:

* `experiment_results/e2_star_expansion/<tag>/<arm>/`: signed recipe,
  initialization report, validation, trend reports.
* `experiment_checkpoints/<tag>-<arm>-40-seed20261013/`: best and last.
* `experiment_results/e2_star_expansion/<tag>/evaluations/`: benchmark metrics
  and restored images.

Use actual raw-image structure ROI errors and signed removed-signal plots on
Rain100L image24 alongside average PSNR/SSIM. E2 expansion does not yet establish
that complete official StarIR's grid preservation has been reproduced. Compare
full versus DFFN to test whether broad attention replacement is necessary;
use existing same-budget continuation results where compatible to assess extra
formal training alone. Do not treat unmatched prior results as a strict control.
