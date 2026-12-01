# Full FreRefine replacement: local cross-band restoration (V2)

This version replaces `frequency_refine` at **all three** AdaIR frequency
scales. It does not keep or call the legacy `FreRefine` implementation. The
outer AdaIR encoder/decoder, the input FFT split, low/high cross-attention,
`channel_cross_agg`, and the final residual path remain unchanged.

At each scale, the replacement:

1. applies a critically sampled 2-D Haar transform to the current restoration
   feature, yielding LL/LH/HL/HH value bands;
2. computes local, position-dependent compatibility between each target band
   and the other three source bands;
3. uses the degraded input and existing low/high guidance as conditioning, but
   transports values only from the current restoration feature;
4. predicts a correction per band, synthesizes it back to the feature grid,
   and passes the result through AdaIR's existing `channel_cross_agg`.

The proposal conditions local transfer on a learned embedding of the degraded
input. The matched `control` uses the same replacement capacity with the input
prompt disabled. The new correction projection is zero-initialized; this makes
the replacement start as identity on the restoration feature, **not** as the
old FreRefine function. Therefore some initial metric loss is possible and
must be measured before treating a training result as evidence for/against the
mechanism. No old-model continuation is required, and no training is launched
by the code changes themselves.

The training launcher defaults to proposal only:

```bash
ADAIR_DRY_RUN=1 bash scripts/run_fre_replace_v2.sh
bash scripts/run_fre_replace_v2.sh
```

The control is an explicitly requested ablation (`ADAIR_ARMS=control`). Test
the prompt interventions with:

```bash
bash scripts/evaluate_fre_replace_v2_test.sh /path/to/proposal.ckpt native
bash scripts/evaluate_fre_replace_v2_test.sh /path/to/proposal.ckpt no_prompt
bash scripts/evaluate_fre_replace_v2_test.sh /path/to/proposal.ckpt shuffle_prompt
```

For a mechanism claim, compare proposal with the matched control and verify
that removing/shuffling the prompt changes the output. Inspect Rain100L,
BSD68 sigma-25, dehazing, low-light, and the fixed diagonal-grid regions (e.g.
image 24); do not infer success from the aggregate metric alone.
