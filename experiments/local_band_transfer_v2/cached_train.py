"""Scoped cached-validation entry, reusing native resume and the existing model."""
import argparse
import json
from pathlib import Path
import train_experiment as shared
from . import continue_train
from .cached_validation import CachedValidationMixin, tagged_dataset


def install(settings):
    original_module, original_data = shared.AdaIRExperiment, shared.AdaIRTrainDataset
    class CachedExperiment(CachedValidationMixin, original_module):
        reference_cache_settings = settings
    shared.AdaIRExperiment = CachedExperiment
    shared.AdaIRTrainDataset = tagged_dataset(original_data)
    return original_module, original_data


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--continuation-config", type=Path, required=True)
    args, _ = p.parse_known_args()
    cfg = json.loads(args.continuation_config.read_text())
    if cfg.get("version") != 2 or cfg["batch_size"] != 8 or cfg["accumulate"] != 1:
        raise RuntimeError("Expected the batch8/cache continuation")
    original_module, original_data = install(cfg["reference_cache"])
    try:
        continue_train.main()
    finally:
        shared.AdaIRExperiment, shared.AdaIRTrainDataset = original_module, original_data


if __name__ == "__main__":
    main()
