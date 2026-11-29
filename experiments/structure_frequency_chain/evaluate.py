"""Native checkpoints only, standard FP32 RGB metrics and optional PNGs."""
import argparse
import sys
import evaluate_experiment as shared
from .model import AdaIR, ARMS, AUDITS, PREFIX
from .runtime import check, native_checkpoint, source_digest


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--intervention',choices=AUDITS,default='native')
    audit,remaining=parser.parse_known_args()
    previous_argv=sys.argv
    original=(shared.build_model,shared.load_checkpoint,shared.evaluation_protocol)
    variants={'cart_ablation_'+PREFIX+a:a for a in ARMS}
    previous_modules={k:shared.MODEL_MODULES.get(k) for k in variants}
    for k in variants:shared.MODEL_MODULES[k]='experiments.structure_frequency_chain.model'
    loaded={}
    def load(path):
        payload=original[1](path);cfg=payload.get('hyper_parameters',{}).get('study_configuration',{})
        check(cfg,training=False);native_checkpoint(path,cfg)
        if payload['hyper_parameters']['model_variant'] not in variants:raise RuntimeError('Wrong checkpoint variant')
        loaded.update(cfg);return payload
    def build(variant,**kwargs):
        if variant not in variants:return original[0](variant,**kwargs)
        net=AdaIR(configuration=PREFIX+loaded['arm']);net.set_chain_audit(audit.intervention);return net
    def protocol(args,variant):
        result=original[2](args,variant)
        result.update(structure_frequency_source_sha256=source_digest(),intervention=audit.intervention)
        return result
    sys.argv=[previous_argv[0],*remaining]
    shared.build_model,shared.load_checkpoint,shared.evaluation_protocol=build,load,protocol
    try:shared.main()
    finally:
        shared.build_model,shared.load_checkpoint,shared.evaluation_protocol=original
        sys.argv=previous_argv
        for k,v in previous_modules.items():
            if v is None:shared.MODEL_MODULES.pop(k,None)
            else:shared.MODEL_MODULES[k]=v


if __name__=='__main__':main()
