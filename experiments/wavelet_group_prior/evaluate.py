"""Whole-image public tests with explicitly recorded proximal interventions."""
import argparse
import sys

import evaluate_experiment as shared
from utils.evaluation_progress import file_digest
from . import register_models
from .operators import AUDITS
from .run import ROOT


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--intervention',choices=AUDITS,default='native')
    p.add_argument('--levels',nargs='+',type=int,choices=(1,2,3),default=[1,2,3])
    extra,remaining = p.parse_known_args()
    register_models()
    opts = shared.build_parser().parse_args(remaining)
    if opts.ckpt is None or opts.identity_baseline:
        raise ValueError('Native trained wavelet-group-prior checkpoint required')
    payload = shared.load_checkpoint(opts.ckpt)
    variant = shared.resolve_variant(payload,opts.model_variant)
    if not variant.startswith('cart_ablation_wavelet_group_prior_') or payload.get('preparation_only'):
        raise ValueError('Not a trained native wavelet-group-prior checkpoint')
    cfg = payload.get('hyper_parameters',{}).get('cfg',{})
    if not cfg.get('code_sha256'):
        raise RuntimeError('Missing pinned implementation hashes')
    for name,digest in cfg['code_sha256'].items():
        if file_digest(ROOT/name)!=digest:
            raise RuntimeError('Changed implementation: '+name)
    del payload
    old_build,old_protocol,old_argv = shared.build_model,shared.evaluation_protocol,sys.argv
    def build(name,**kwargs):
        net = old_build(name,**kwargs)
        net.set_intervention(extra.intervention,extra.levels)
        return net
    def protocol(args,name):
        return dict(old_protocol(args,name),wavelet_group_prior_intervention=extra.intervention,
            wavelet_group_prior_levels=extra.levels)
    try:
        shared.build_model,shared.evaluation_protocol = build,protocol
        sys.argv = [sys.argv[0],*remaining]
        shared.main()
    finally:
        shared.build_model,shared.evaluation_protocol,sys.argv = old_build,old_protocol,old_argv


if __name__ == '__main__':
    main()
