"""Evaluate Fourier-order checkpoints; optionally intervene on scan ordering."""
import argparse
import sys

import evaluate_experiment as shared
from utils.model_factory import build_model as default_build_model
from .model import ARMS, ORDERS, AdaIR


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--scan-order", choices=("native", *ORDERS), default="native")
    audit, remaining = parser.parse_known_args()
    old_build, old_argv = shared.build_model, sys.argv

    def build(variant, **kwargs):
        net = default_build_model(variant, **kwargs)
        if variant.startswith("cart_ablation_fourier_order_"):
            if audit.scan_order != "native":
                net.set_frequency_order_intervention(audit.scan_order)
        return net

    try:
        shared.build_model = build
        sys.argv = [sys.argv[0], *remaining]
        shared.main()
    finally:
        shared.build_model = old_build
        sys.argv = old_argv


if __name__ == "__main__":
    main()
