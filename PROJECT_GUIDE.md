# Project guide

This workspace contains the official AdaIR implementation plus a long-running
sequence of research branches. Keep the original model and each experiment's
isolated implementation separate: experiment modules often have their own
checkpoint format, data protocol, and evaluator.

## Canonical entry points

| Purpose | Files |
| --- | --- |
| Official AdaIR train/test | `train.py`, `test.py`, `options.py`, `net/model.py`, `utils/` |
| Original architecture for research comparisons | `net/model_original.py` |
| Training-equivalent fast path for small patches | `net/model_original_runtime.py` |
| Shared variant-based experiment runner | `train_experiment.py`, `evaluate_experiment.py`, `utils/model_factory.py` |
| Isolated research implementations | `experiments/<study>/` and matching `scripts/run_*.sh` / `scripts/evaluate_*.sh` |
| External reference implementations | `third_party/` (retain provenance/license files) |

Use `python train.py` / `python test.py` only for the official pipeline. For a
research branch, use that branch's wrapper under `scripts/`; do not substitute
the generic evaluator unless the experiment explicitly registers its model.

## Current research map

There is no training or evaluation process running at the time this guide was
written. Recent development is concentrated in:

1. `experiments/starir_skip_matching/` — latest code branch; launched with
   `scripts/run_starir_skip_matching.sh`, evaluated with
   `scripts/evaluate_starir_skip_matching.sh`.
2. `experiments/starir_filter_scope/` and
   `experiments/starir_conditional_filter/` — adjacent StarIR-inspired studies.
3. `experiments/bottleneck_afem/` and
   `experiments/bottleneck_afem_continue/` — RFEM+AFEM line. Its selected
   checkpoint is a useful prior comparison, not a proven general improvement;
   consult its test summaries before citing it.

Older studies (TKSA/sparse attention, RGB/KBA/MSFN, restoration-state, and
encoder/decoder transfer variants) remain under `experiments/`, `net/`, and
`utils/`; these research directories have been preserved. The standalone
early CRUR/DCFR and CART expert/router audit scripts and their dedicated tests
have been retired. CRUR/DCFR launchers that had previously been archived were
also deleted at the user's request; the deletion record is in
`cleanup_reports/code-archive-20261022-wavelet.json`.

Some older model and training helpers remain because the shared
`train_experiment.py`, `utils/model_factory.py`, and later experiment fixtures
still reference them. Do not remove those shared pieces or any recent
experiment package as part of this cleanup; a future full retirement would
need a coordinated refactor of the shared runner first.

## Where outputs live

- `ckpt/`: official/reference weights.
- `experiment_checkpoints/`: generated experiment checkpoints.
- `experiment_logs/`: Lightning logs and hyperparameters.
- `experiment_results/`: metrics, images, and evaluation summaries.
- `data_reduced/`: reduced training data and generated split lists.
- `cleanup_reports/`: records of previous cleanup operations; retain these.

These large local assets are intentionally not part of source cleanup. Keep
results paired with the exact experiment code/configuration used to produce
them. Never infer the best model from `last.ckpt` alone; use the experiment's
selected checkpoint and its recorded test summary.

## Maintenance rules

- Do not edit the official `net/model.py` just to prototype an experiment;
  place isolated changes in `experiments/<study>/model.py`.
- Keep each training/evaluation wrapper paired with its experiment package.
- Before removing a model variant, remove or update its model-factory mapping,
  tests, launchers, and checkpoint-evaluation path together.
- Preserve datasets, checkpoints, metrics, visualizations, and cleanup reports
  unless a separate cleanup request names the exact targets.
- `EXPERIMENTS.md` is a chronological notebook. New current-state instructions
  belong here so old recipes are not mistaken for active recommendations.

## Quick checks

```bash
# Show local modifications without touching generated assets
git status --short

# List experiment packages and runnable wrappers
find experiments -mindepth 1 -maxdepth 1 -type d | sort
find scripts -maxdepth 1 -type f | sort

# Run lightweight model/unit checks
pytest -q
```
