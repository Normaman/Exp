"""Run standard whole-image tests with an E3 write-back checkpoint."""

import argparse
import sys

import evaluate_experiment as shared
from utils.evaluation_progress import file_digest
from . import PREFIX, register_models
from .operators import MODES
from .run import ROOT


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--intervention", choices=MODES, default="native")
    extra, remaining = parser.parse_known_args()
    register_models()
    opts = shared.build_parser().parse_args(remaining)
    if opts.ckpt is None or opts.identity_baseline:
        raise ValueError("A trained E3 write-back checkpoint is required")
    payload = shared.load_checkpoint(opts.ckpt)
    variant = shared.resolve_variant(payload, opts.model_variant)
    pinned = payload.get("hyper_parameters", {}).get("cfg", {}).get("code_sha256", {})
    if not variant.startswith("cart_ablation_" + PREFIX) or not pinned:
        raise ValueError("Use a native E3 write-back checkpoint")
    for file, sha in pinned.items():
        if file_digest(ROOT / file) != sha:
            raise RuntimeError(f"Changed implementation: {file}")
    del payload
    build, protocol, argv = shared.build_model, shared.evaluation_protocol, sys.argv

    def build_with_intervention(name, **kwargs):
        model = build(name, **kwargs)
        model.set_intervention(extra.intervention)
        return model

    try:
        shared.build_model = build_with_intervention
        shared.evaluation_protocol = lambda args, name: dict(protocol(args, name),
                                                             e3_writeback_intervention=extra.intervention)
        sys.argv = [argv[0], *remaining]
        shared.main()
    finally:
        shared.build_model, shared.evaluation_protocol, sys.argv = build, protocol, argv


if __name__ == "__main__":
    main()
