"""Standard public evaluation plus separate intra/cross writeback interventions."""
import argparse
import sys

import evaluate_experiment as shared
from utils.evaluation_progress import file_digest
from . import register_models
from .operators import AUDITS
from .run import ROOT


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--intervention",choices=AUDITS,default="native")
    p.add_argument("--levels",nargs="+",type=int,choices=(1,2,3),default=[1,2,3])
    extra,remaining = p.parse_known_args()
    register_models()
    opts = shared.build_parser().parse_args(remaining)
    if opts.ckpt is None or opts.identity_baseline:
        raise ValueError("Native split-band checkpoint required")
    payload = shared.load_checkpoint(opts.ckpt)
    variant = shared.resolve_variant(payload,opts.model_variant)
    if not variant.startswith("cart_ablation_split_band_recovery_"):
        raise ValueError("Wrong checkpoint family")
    pinned = payload.get("hyper_parameters",{}).get("cfg",{}).get("code_sha256",{})
    for name in ("experiments/split_band_recovery/model.py","experiments/split_band_recovery/operators.py"):
        if pinned.get(name) != file_digest(ROOT/name):
            raise RuntimeError("Changed model implementation: "+name)
    del payload
    old_build,old_protocol,old_argv = shared.build_model,shared.evaluation_protocol,sys.argv
    def construct(variant,**kwargs):
        net = old_build(variant,**kwargs)
        net.set_intervention(extra.intervention,extra.levels)
        return net
    def protocol(args,variant):
        return dict(old_protocol(args,variant),split_band_intervention=extra.intervention,split_band_levels=extra.levels)
    try:
        shared.build_model,shared.evaluation_protocol = construct,protocol
        sys.argv = [sys.argv[0],*remaining]
        shared.main()
    finally:
        shared.build_model,shared.evaluation_protocol,sys.argv = old_build,old_protocol,old_argv


if __name__ == "__main__":
    main()
