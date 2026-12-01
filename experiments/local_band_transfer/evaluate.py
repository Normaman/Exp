"""Evaluate local-band-transfer checkpoints with prompt interventions."""

import argparse
import sys

import evaluate_experiment as shared
from utils.model_factory import build_model as default_build_model


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--band-prompt", choices=("native", "no_prompt", "shuffle_prompt"),
                        default="native")
    audit, remaining = parser.parse_known_args()
    old_build, old_argv = shared.build_model, sys.argv

    def build(variant, **kwargs):
        model = default_build_model(variant, **kwargs)
        if variant.startswith("cart_ablation_local_band_transfer_"):
            model.set_local_band_intervention(audit.band_prompt)
        return model

    try:
        shared.build_model = build
        sys.argv = [sys.argv[0], *remaining]
        shared.main()
    finally:
        shared.build_model, sys.argv = old_build, old_argv


if __name__ == "__main__":
    main()
