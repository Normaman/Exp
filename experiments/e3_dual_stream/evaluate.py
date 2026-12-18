"""Whole-image evaluation of trained E3 routing arms."""

import argparse
import sys

import evaluate_experiment as shared
from utils.evaluation_progress import file_digest
from . import MODES, PREFIX, register_models
from .run import ROOT


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--intervention", choices=MODES, default="native")
    extra, remaining = parser.parse_known_args()
    register_models()
    opts = shared.build_parser().parse_args(remaining)
    if opts.ckpt is None or opts.identity_baseline:
        raise ValueError("A trained E3 dual stream checkpoint is required")
    ckpt = shared.load_checkpoint(opts.ckpt)
    variant = shared.resolve_variant(ckpt, opts.model_variant)
    pinned = ckpt.get("hyper_parameters", {}).get("cfg", {}).get("code_sha256", {})
    if not variant.startswith("cart_ablation_" + PREFIX) or not pinned:
        raise ValueError("Use a native E3 dual stream checkpoint")
    for name, digest in pinned.items():
        if file_digest(ROOT / name) != digest:
            raise RuntimeError(f"Changed implementation: {name}")
    del ckpt
    build, protocol, argv = shared.build_model, shared.evaluation_protocol, sys.argv

    def build_model(name, **kwargs):
        model = build(name, **kwargs)
        model.set_intervention(extra.intervention)
        return model

    try:
        shared.build_model = build_model
        shared.evaluation_protocol = lambda args, name: dict(protocol(args, name),
                                                             e3_dual_stream_intervention=extra.intervention)
        sys.argv = [argv[0], *remaining]
        shared.main()
    finally:
        shared.build_model, shared.evaluation_protocol, sys.argv = build, protocol, argv


if __name__ == "__main__":
    main()
