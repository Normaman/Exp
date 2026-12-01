"""Scoped constant-LR adaptation; retain native optimizer and loop restoration."""
import argparse
import json
from pathlib import Path

from utils.schedulers import LinearWarmupCosineAnnealingLR


class ConstantAdaptationLR(LinearWarmupCosineAnnealingLR):
    """Keep native epoch counters/state format, but never decay the group LRs."""

    def get_lr(self):
        return list(self.base_lrs)

    def _get_closed_form_lr(self):
        return list(self.base_lrs)


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--continuation-config", type=Path, required=True)
    args, _ = p.parse_known_args()
    cfg = json.loads(args.continuation_config.read_text())
    if cfg.get("version") != 3 or cfg.get("schedule") != "constant_adaptation":
        raise RuntimeError("Expected a fixed-LR adaptation configuration")
    from .continue_run import torch_load
    from .adaptation_run import validate_adapted_checkpoint
    from . import continue_train, cached_train
    import train_experiment as shared
    import sys

    resume = sys.argv[sys.argv.index("--resume") + 1]
    saved = torch_load(resume)
    validate_adapted_checkpoint(saved, cfg)
    del saved
    original_scheduler = shared.LinearWarmupCosineAnnealingLR
    original_module, original_data = cached_train.install(cfg["reference_cache"])
    cached_module = shared.AdaIRExperiment

    class AdaptationExperiment(cached_module):
        def on_save_checkpoint(self, checkpoint):
            super().on_save_checkpoint(checkpoint)
            checkpoint["fre_replace_v2_adaptation"] = cfg["transition"]

        def on_validation_epoch_end(self):
            super().on_validation_epoch_end()
            if self.trainer.sanity_checking:
                return
            # Persist completed validation windows; reporting never changes LR
            # or stops training. Metrics for the current model are recomputed.
            from .adaptation_run import record_report
            record_report(cfg, self.current_epoch + 1, self._validation_stats,
                          shared.TASK_NAMES)

    try:
        shared.AdaIRExperiment = AdaptationExperiment
        shared.LinearWarmupCosineAnnealingLR = ConstantAdaptationLR
        continue_train.main()
    finally:
        shared.LinearWarmupCosineAnnealingLR = original_scheduler
        shared.AdaIRExperiment, shared.AdaIRTrainDataset = original_module, original_data


if __name__ == "__main__":
    main()
