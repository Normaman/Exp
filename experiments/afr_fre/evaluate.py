"""Use standard test metrics/images with explicitly tagged AFR interventions."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import evaluate_experiment as shared
from utils.evaluation_progress import file_digest
from utils.model_factory import build_model
from . import register_models
from .operators import AUDITS
from .run import ROOT


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--intervention", choices=AUDITS, default="native")
    parser.add_argument("--levels", nargs="+", type=int, choices=(1, 2, 3), default=[1, 2, 3])
    extra, remaining = parser.parse_known_args()
    register_models()
    opts = shared.build_parser().parse_args(remaining)
    if opts.ckpt is None or opts.identity_baseline:
        raise ValueError("This entry requires a trained AFR replacement checkpoint")
    payload = shared.load_checkpoint(opts.ckpt)
    variant = shared.resolve_variant(payload, opts.model_variant)
    if not variant.startswith("cart_ablation_afr_fre_"):
        raise ValueError("Not an AFR replacement model")
    if payload.get("hyper_parameters", {}).get("model_variant") != variant:
        raise ValueError("Use a trained matching AFR checkpoint, not an original/other-arm checkpoint")
    pinned = payload.get("hyper_parameters", {}).get("cfg", {}).get("code_sha256", {})
    implementations = ("experiments/afr_fre/model.py", "experiments/afr_fre/operators.py",
                       "experiments/local_band_transfer_v2/operators.py")
    for name in implementations:
        if name in pinned and pinned[name] != file_digest(ROOT / name):
            raise RuntimeError(f"Model implementation differs from training: {name}")
    del payload
    if opts.result_name is None:
        remaining += ["--result-name", f"{opts.ckpt.parent.name}-{opts.ckpt.stem}-{extra.intervention}-s{''.join(map(str, extra.levels))}"]
    old_build, old_protocol, old_argv = shared.build_model, shared.evaluation_protocol, sys.argv

    def construct(variant, **kwargs):
        model = build_model(variant, **kwargs)
        model.set_intervention(extra.intervention, levels=extra.levels)
        return model

    def protocol(args, variant):
        return dict(old_protocol(args, variant), afr_intervention=extra.intervention, afr_levels=extra.levels,
                    afr_implementation_sha256={n: file_digest(ROOT / n) for n in implementations})

    try:
        shared.build_model, shared.evaluation_protocol = construct, protocol
        sys.argv = [sys.argv[0], *remaining]
        shared.main()
    finally:
        shared.build_model, shared.evaluation_protocol, sys.argv = old_build, old_protocol, old_argv


if __name__ == "__main__":
    main()
