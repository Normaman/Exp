"""Native Lightning continuation entry. Does not change the restoration model."""
import argparse
import json
from pathlib import Path
import sys

from .continue_run import file_hash, torch_load


def main():
    small = argparse.ArgumentParser(add_help=False)
    small.add_argument("--continuation-config", type=Path, required=True)
    extra, remaining = small.parse_known_args()
    cfg = json.loads(extra.continuation_config.read_text())
    for name, expected in cfg["continuation_code_sha256"].items():
        if file_hash(Path(__file__).parent / name) != expected:
            raise RuntimeError("Continuation implementation changed")
    import train_experiment as shared
    # Match train_experiment.py's script entry point (not run on import).
    import torch
    torch.set_float32_matmul_precision("high")
    opts = shared.build_parser().parse_args(remaining)
    if (opts.run_name != cfg["run_name"] or opts.epochs != cfg["epochs"] or
            opts.batch_size != cfg["batch_size"] or opts.accumulate_grad_batches != cfg["accumulate"] or
            opts.model_variant != cfg["model_variant"] or opts.resume is None or opts.init_backbone is not None):
        raise RuntimeError("CLI/continuation configuration mismatch")
    saved = torch_load(opts.resume)
    completed = int(saved["epoch"]) + 1
    updates = cfg["source_recipe"]["samples_per_epoch"] // (cfg["batch_size"] * cfg["accumulate"])
    if (saved["global_step"] != completed * updates or saved["lr_schedulers"][0]["max_epochs"] != cfg["epochs"] or
            saved["hyper_parameters"]["model_variant"] != cfg["model_variant"]):
        raise RuntimeError("Native checkpoint epoch/update/scheduler/model mismatch")
    print(f"Native resume: {completed} complete epochs, {saved['global_step']} updates; "
          f"optimizer moments and current LRs retained: {[g['lr'] for g in saved['optimizer_states'][0]['param_groups']]}", flush=True)
    del saved
    original = shared.AdaIRTrainDataset

    class ContinuedDataset(original):
        def __init__(self, args):
            super().__init__(args)
            if self.is_training:
                # The original trainer did not checkpoint sampler/worker RNG.
                # Skip completed draws instead of restarting epoch1's sequence.
                # Worker crop RNG is not reconstructible: this is NOT bitwise
                # identical to uninterrupted training or to the old microbatch.
                for _ in range(completed):
                    list(iter(self.sampler))
                print(f"Sampler advanced past {completed} completed epoch draw budgets; "
                      "worker augmentations are not bitwise-resumed.", flush=True)

    old_argv = sys.argv
    try:
        shared.AdaIRTrainDataset = ContinuedDataset
        sys.argv = [sys.argv[0], *remaining]
        shared.main()
    finally:
        shared.AdaIRTrainDataset = original
        sys.argv = old_argv


if __name__ == "__main__":
    main()
