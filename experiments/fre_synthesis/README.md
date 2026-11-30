# Fre analysis–synthesis ablation

This is a local, independent experiment package. It does not edit the original
AdaIR implementation or any earlier experiment. All three arms start from the
official AdaIR checkpoint and share the established soft-band + bottleneck
AFEM carrier, original cross-frequency attention, original FreRefine, and
original terminal cross-attention.

## What changes

| Arm | Frequency analysis | Position-dependent correction |
| --- | --- | --- |
| `soft` | Existing complementary soft masks; each inverse FFT uses magnitude | None |
| `signed` | Signed real low band and residual high band, so `low + high = embedded` | None |
| `synthesis` | Same signed complementary decomposition | Three Fre scales each predict local low/high corrections from current, low, and high features |

The `synthesis` correction head is zero-initialized. Its untrained output is
therefore identical to the `signed` arm at initialization. The three arms let
the experiment distinguish the effect of signed analysis from the additional
local correction. The proposal retains the pretrained FreRefine as the stable
base and learns local changes to the two bands before that synthesis step.

This is an experimental mechanism, not an established improvement. Exact
complementarity is guaranteed at the FP32 analysis output; downstream mixed
precision operations can introduce normal rounding. The signed bands are
features, not clean-image frequency components or degradation labels.

## Train

```bash
bash scripts/run_fre_synthesis.sh --dry-run
bash scripts/run_fre_synthesis.sh
```

By default this trains only the final `synthesis` arm for 20 epochs from
`ckpt/adair5d.ckpt`: 3072 draws/epoch, five equal task
probabilities, denoising sigma 25 only, 128-pixel patches, batch 2 with
accumulation 4, constant learning rates (backbone `2e-6`, frequency modules
`2e-5`, new correction `5e-5`), and L1 reconstruction loss. Validation uses a
fixed scene-grouped holdout from the training directory; it is not test-set
performance. Every five epochs, the synthesis arm measures the effect of
bypassing or shuffling the local corrections one scale at a time. There is no
automatic early stop or learning-rate change.

The other two arms remain available for controlled comparisons:

```bash
bash scripts/run_fre_synthesis.sh --arms soft signed synthesis --dry-run
bash scripts/run_fre_synthesis.sh --arms synthesis --until-epoch 5
bash scripts/run_fre_synthesis.sh --arms synthesis --resume
```

Use a new `--tag` if the recipe changes. Formal training requires an idle GPU;
the launcher refuses to overlap another project process. Dry-run writes no
files and starts no model or training process.

## Evaluate

```bash
bash scripts/evaluate_fre_synthesis.sh \
  --ckpt experiment_checkpoints/fre-synthesis-v1-synthesis/best.ckpt \
  --data-root /path/to/test
```

The evaluator defaults to denoising sigma 25 and supports the shared full-test
metrics/image-output options. Local-correction intervention examples:

```bash
bash scripts/evaluate_fre_synthesis.sh --ckpt /path/to/best.ckpt \
  --data-root /path/to/test --intervention off --intervention-scales 1 2 3
bash scripts/evaluate_fre_synthesis.sh --ckpt /path/to/best.ckpt \
  --data-root /path/to/test --intervention shuffle --intervention-scales 3
```
