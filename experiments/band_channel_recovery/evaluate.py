"""Public whole-image evaluator and explicitly named interaction interventions."""
import argparse
import sys

import evaluate_experiment as shared
from utils.evaluation_progress import file_digest
from . import register_models
from .operators import AUDITS
from .run import ROOT


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--intervention',choices=AUDITS,default='native')
    p.add_argument('--levels',nargs='+',type=int,choices=(1,2,3),default=[1,2,3])
    extra,remaining=p.parse_known_args();register_models()
    opts=shared.build_parser().parse_args(remaining)
    if opts.ckpt is None or opts.identity_baseline:
        raise ValueError('Native trained band-channel recovery checkpoint required')
    payload=shared.load_checkpoint(opts.ckpt)
    variant=shared.resolve_variant(payload,opts.model_variant)
    if not variant.startswith('cart_ablation_band_channel_recovery_') or payload.get('preparation_only'):
        raise ValueError('Not a trained native band-channel recovery checkpoint')
    pinned=payload.get('hyper_parameters',{}).get('cfg',{}).get('code_sha256',{})
    for name in ('experiments/band_channel_recovery/model.py','experiments/band_channel_recovery/operators.py'):
        if pinned.get(name)!=file_digest(ROOT/name):
            raise RuntimeError('Changed model implementation: '+name)
    del payload
    old_build,old_protocol,old_argv=shared.build_model,shared.evaluation_protocol,sys.argv
    def build(variant,**kwargs):
        net=old_build(variant,**kwargs);net.set_intervention(extra.intervention,extra.levels);return net
    def protocol(args,variant):
        return dict(old_protocol(args,variant),band_channel_recovery_intervention=extra.intervention,band_channel_recovery_levels=extra.levels)
    try:
        shared.build_model,shared.evaluation_protocol=build,protocol
        sys.argv=[sys.argv[0],*remaining];shared.main()
    finally:
        shared.build_model,shared.evaluation_protocol,sys.argv=old_build,old_protocol,old_argv


if __name__=='__main__':
    main()
