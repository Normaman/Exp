"""Evaluate raw official StarIR weights using the continuation study's protocol."""

import argparse
from pathlib import Path
import sys

import evaluate_experiment as shared
from experiments.starir_local_frequency.model import StarIR
from experiments.starir_local_frequency.run import ensure_idle
from utils.evaluation_progress import file_digest


VARIANT = "starir_official"
ROOT = Path(__file__).resolve().parents[1]


def main():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--model-variant", choices=[VARIANT], default=VARIANT)
    _, remaining = selector.parse_known_args()
    previous_argv = sys.argv
    original_build = shared.build_model
    original_protocol = shared.evaluation_protocol
    previous_module = shared.MODEL_MODULES.get(VARIANT)
    shared.MODEL_MODULES[VARIANT] = "experiments.starir_local_frequency.model"
    sys.argv = [sys.argv[0], *remaining, "--model-variant", VARIANT]

    def build(variant, **kwargs):
        if variant == VARIANT:
            # Identical inference/padding to the study's unmodified baseline.
            # Shared evaluation strictly loads all official state_dict tensors.
            return StarIR("baseline")
        return original_build(variant, **kwargs)

    def protocol(args, variant):
        result = original_protocol(args, variant)
        result["padding"] = "right/bottom replicate to multiple32, then unpad"
        result["intervention"] = "native"
        paths = [Path(__file__).resolve(),
                 ROOT / "experiments/starir_local_frequency/model.py",
                 ROOT / "third_party/starir_reference/official_all_in_one_model.py",
                 ROOT / "third_party/starir_reference/provenance.json"]
        result["official_starir_sources"] = {
            str(path.relative_to(ROOT)): file_digest(path) for path in paths
        }
        return result

    shared.build_model = build
    shared.evaluation_protocol = protocol
    try:
        if "--cpu" not in remaining and "--help" not in remaining and "-h" not in remaining:
            ensure_idle()
        shared.main()
    finally:
        shared.build_model = original_build
        shared.evaluation_protocol = original_protocol
        sys.argv = previous_argv
        if previous_module is None:
            shared.MODEL_MODULES.pop(VARIANT, None)
        else:
            shared.MODEL_MODULES[VARIANT] = previous_module


if __name__ == "__main__":
    main()
