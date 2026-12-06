"""Native scale-safe A/B/C public-test evaluation; never accepts damaged v1."""
import argparse
import sys

import evaluate_experiment as shared
from utils.evaluation_progress import file_digest
from . import register_models
from .run import ROOT


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--intervention",choices=("native","fixed_transform","no_detail_correction","no_coarse_correction"),default="native")
    extra,remaining = p.parse_known_args()
    register_models()
    opts = shared.build_parser().parse_args(remaining)
    if opts.ckpt is None or opts.identity_baseline:
        raise ValueError("Native scale-safe checkpoint required")
    payload = shared.load_checkpoint(opts.ckpt)
    variant = shared.resolve_variant(payload,opts.model_variant)
    if not variant.startswith("cart_ablation_fre_scale_reset_"):
        raise ValueError("Wrong model family; old v1 reset weights are incompatible")
    if variant.endswith("_A") and extra.intervention != "native":
        raise ValueError("Lifting interventions do not apply to A")
    if variant.endswith("_B") and extra.intervention == "fixed_transform":
        raise ValueError("B already uses fixed Haar")
    pinned = payload.get("hyper_parameters",{}).get("cfg",{}).get("code_sha256",{})
    for name in ("experiments/fre_scale_reset/model.py","experiments/fre_reset_ablation/model.py","experiments/lifting_recovery/operators.py"):
        if pinned.get(name) != file_digest(ROOT/name):
            raise RuntimeError("Changed model implementation: "+name)
    del payload
    old_build,old_protocol,old_argv = shared.build_model,shared.evaluation_protocol,sys.argv
    def construct(variant,**kwargs):
        net = old_build(variant,**kwargs)
        net.set_intervention(extra.intervention)
        return net
    def protocol(args,variant):
        return dict(old_protocol(args,variant),scale_safe_reset_intervention=extra.intervention)
    try:
        shared.build_model,shared.evaluation_protocol = construct,protocol
        sys.argv = [sys.argv[0],*remaining]
        shared.main()
    finally:
        shared.build_model,shared.evaluation_protocol,sys.argv = old_build,old_protocol,old_argv


if __name__ == "__main__":
    main()
