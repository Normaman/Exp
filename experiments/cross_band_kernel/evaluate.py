"""Standard test protocol with explicit, checkpoint-tagged interventions."""
import argparse
import sys
import evaluate_experiment as shared
from utils.evaluation_progress import file_digest
from . import register_models
from .operators import MODES
from .run import ROOT


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--intervention",choices=MODES,default="native")
    p.add_argument("--levels",nargs="+",type=int,choices=(1,2,3),default=[1,2,3])
    extra,remaining = p.parse_known_args()
    register_models()
    opts = shared.build_parser().parse_args(remaining)
    if opts.ckpt is None or opts.identity_baseline:
        raise ValueError("Requires a native cross-band-kernel formal checkpoint")
    payload = shared.load_checkpoint(opts.ckpt)
    variant = shared.resolve_variant(payload,opts.model_variant)
    if not variant.startswith("cart_ablation_cross_band_kernel_"):
        raise ValueError("Wrong model family")
    pinned = payload.get("hyper_parameters",{}).get("cfg",{}).get("code_sha256",{})
    for name in ("experiments/cross_band_kernel/model.py","experiments/cross_band_kernel/operators.py"):
        if not pinned.get(name) or pinned[name] != file_digest(ROOT/name):
            raise RuntimeError("Model implementation differs from training")
    del payload
    old_build,old_protocol,old_argv = shared.build_model,shared.evaluation_protocol,sys.argv
    def construct(variant,**kwargs):
        model = old_build(variant,**kwargs)
        model.set_intervention(extra.intervention,levels=extra.levels)
        return model
    def protocol(args,variant):
        return dict(old_protocol(args,variant),cross_band_kernel_intervention=extra.intervention,levels=extra.levels)
    try:
        shared.build_model,shared.evaluation_protocol = construct,protocol
        sys.argv = [sys.argv[0],*remaining]
        shared.main()
    finally:
        shared.build_model,shared.evaluation_protocol,sys.argv = old_build,old_protocol,old_argv


if __name__ == "__main__":
    main()
