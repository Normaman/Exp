# Local multi-band residual transfer

This experiment keeps AdaIR's outer encoder/decoder and frequency-module
interfaces, but adds a different interaction inside each of `fre1`, `fre2`,
and `fre3`. Restoration features are decomposed into four critically sampled
Haar subbands. Each target subband receives position-dependent messages from
the other three subbands. A learned embedding of the degraded input supplies
the local condition for the transfer gates; the transferred values come from
the current restoration feature, not from a clean target or task label.

The correction is synthesized back to the feature grid and added around the
pretrained `FreRefine` result. Its output projection starts at zero, so the
initial function is exactly the official AdaIR carrier. This is deliberately a
safe migration first: it tests whether local multiband interaction contributes
without losing the existing global low/high path at initialization. It is not
a claim that the old path has been proven defective or that the new mechanism
will improve every task.

## Arms

| arm | difference |
|---|---|
| `baseline` | Fixed-soft-band AdaIR carrier, no new transfer block; existing reference only, not rerun |
| `control` | Same three-scale transfer capacity, degraded-image prompt disabled |
| `proposal` | Same transfer block, local degraded-image prompt enabled |

The default script trains only `proposal`. The matched `control` remains
available as a separately requested ablation; the baseline is an existing
reference and is deliberately excluded from the default run:

```bash
ADAIR_DRY_RUN=1 bash scripts/run_local_band_transfer.sh
bash scripts/run_local_band_transfer.sh
```

Override `ADAIR_ARMS`, `ADAIR_EPOCHS`, `ADAIR_TAG`, and `ADAIR_INIT_CKPT` if
needed. No original-model continuation is needed. The script only launches
when explicitly run; no training is started by importing or editing these files.

For the proposal checkpoint, compare the native prompt with prompt removal and
spatial shuffling using the same test protocol:

```bash
bash scripts/evaluate_local_band_transfer_test.sh /path/to/proposal.ckpt native
bash scripts/evaluate_local_band_transfer_test.sh /path/to/proposal.ckpt no_prompt
bash scripts/evaluate_local_band_transfer_test.sh /path/to/proposal.ckpt shuffle_prompt
```

The evidence gate is proposal > matched control on Rain100L and BSD68 sigma-25,
without a material loss on dehazing/low-light, plus a measurable output or
metric change under prompt interventions. Inspect the fixed diagonal-grid ROI
(including image 24) as well as aggregate PSNR/SSIM. A gain over baseline alone
does not isolate prompt conditioning; proposal-vs-control does.
