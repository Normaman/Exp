"""Resume the same data stream and AdamW state with a NEW constant-LR schedule."""

import argparse
import math
from pathlib import Path

import torch

from experiments.sparse_attention import train as original
from experiments.sparse_attention.runtime import source_digest, training_data_digest
from utils.evaluation_progress import file_digest, protocol_digest

SCHEDULE = "groupwise_recovery_warmup_constant"


def implementation_digest():
    root = Path(__file__).resolve().parents[2]
    paths = sorted(Path(__file__).parent.glob("*.py")) + [root / "scripts/run_sparse_attention_recovery.sh"]
    return protocol_digest([(str(p.relative_to(root)), file_digest(p)) for p in paths])


def recovery_factor(step, start_step, warmup_updates, start_factor):
    if start_step < 0 or warmup_updates <= 0 or not math.isfinite(start_factor) or not 0 < start_factor <= 1:
        raise ValueError("Invalid recovery schedule")
    progress = min(max((step - start_step) / warmup_updates, 0.), 1.)
    return start_factor + (1. - start_factor) * progress


def validate_checkpoint(checkpoint):
    hp = checkpoint["hyper_parameters"]
    recovery = hp["lr_recovery"]
    if hp["lr_schedule"] != SCHEDULE:
        raise RuntimeError("Not a prepared LR-recovery checkpoint")
    if recovery["implementation_sha256"] != implementation_digest():
        raise RuntimeError("Recovery implementation changed; do not silently resume")
    if hp["source_sha256"] != source_digest() or hp["training_data_sha256"] != training_data_digest():
        raise RuntimeError("Original source or training data changed")
    if file_digest(hp["reference_backbone"]) != hp["official_sha256"]:
        raise RuntimeError("Official reference changed")
    step = checkpoint["global_step"]
    if step != (checkpoint["epoch"] + 1) * hp["updates_per_epoch"]:
        raise RuntimeError("Recovery requires a completed-epoch checkpoint")
    if not recovery["start_step"] <= step <= hp["max_epochs"] * hp["updates_per_epoch"]:
        raise RuntimeError("Invalid recovery step range")
    if len(checkpoint["optimizer_states"]) != 1 or len(checkpoint["lr_schedulers"]) != 1:
        raise RuntimeError("Expected one optimizer and scheduler")
    if checkpoint["lr_schedulers"][0]["last_epoch"] != step:
        raise RuntimeError("Scheduler/global-step mismatch")
    for group in checkpoint["optimizer_states"][0]["param_groups"]:
        name = group["name"]
        expected = recovery["peak_lrs"][name] * recovery_factor(
            step, recovery["start_step"], recovery["warmup_updates"], recovery["start_factors"][name])
        if not math.isclose(group["lr"], expected, rel_tol=1e-8, abs_tol=1e-14):
            raise RuntimeError(f"Restored LR does not match new schedule: {name}")
    return recovery


class RecoveryExperiment(original.SparseAttentionExperiment):
    def __init__(self, *args, recovery, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_hyperparameters(dict(lr_schedule=SCHEDULE, lr_recovery=recovery))

    def configure_optimizers(self):
        result = super().configure_optimizers()
        optimizer = result["optimizer"]
        recovery = self.hparams.lr_recovery
        # Keep the original parameter groups/order and AdamW hyperparameters.
        # Lightning restores moments, group rates and absolute scheduler step
        # from the prepared checkpoint AFTER this method is called.
        functions = [lambda step, name=g["name"]: recovery_factor(
            step, recovery["start_step"], recovery["warmup_updates"],
            recovery["start_factors"][name]) for g in optimizer.param_groups]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, functions)
        result["lr_scheduler"]["scheduler"] = scheduler
        return result

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if (checkpoint["hyper_parameters"].get("lr_recovery") != self.hparams.lr_recovery
                or checkpoint["hyper_parameters"].get("lr_schedule") != SCHEDULE):
            raise RuntimeError("Recovery metadata changed")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--resume", type=Path, required=True)
    args, _ = parser.parse_known_args()
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False, mmap=True)
    recovery = validate_checkpoint(checkpoint)
    del checkpoint

    class ConfiguredRecovery(RecoveryExperiment):
        def __init__(self, *a, **kw):
            super().__init__(*a, recovery=recovery, **kw)

    previous = original.SparseAttentionExperiment
    try:
        original.SparseAttentionExperiment = ConfiguredRecovery
        original.main()
    finally:
        original.SparseAttentionExperiment = previous


if __name__ == "__main__":
    main()
