"""Evaluate frequency-relation checkpoints with causal relation interventions."""
import argparse
import sys

import evaluate_experiment as shared
from utils.model_factory import build_model as default_build_model


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--relation-intervention", choices=(
        "native", "no_frequency", "shuffle_frequency", "spatial"), default="native")
    audit, remaining = parser.parse_known_args()
    old_build, old_argv = shared.build_model, sys.argv

    def build(variant, **kwargs):
        net = default_build_model(variant, **kwargs)
        if variant.startswith("cart_ablation_frequency_relation_"):
            net.set_frequency_relation_intervention(audit.relation_intervention)
        return net

    try:
        shared.build_model = build
        sys.argv = [sys.argv[0], *remaining]
        shared.main()
    finally:
        shared.build_model, sys.argv = old_build, old_argv


if __name__ == "__main__":
    main()
