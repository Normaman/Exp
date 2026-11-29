"""Use unchanged standard RGB evaluation, with process-local StarIR loading."""
import argparse
import sys
import evaluate_experiment as shared
from utils.evaluation_progress import protocol_digest
from .model import StarIR,ARMS
from .runtime import source_digest


def main():
    audit_parser=argparse.ArgumentParser(add_help=False)
    audit_parser.add_argument('--intervention',choices=['native','bypass','uniform','shuffle'],default='native')
    audit,remaining=audit_parser.parse_known_args()
    previous_argv=sys.argv
    sys.argv=[sys.argv[0],*remaining]
    original_build,original_protocol,original_load=shared.build_model,shared.evaluation_protocol,shared.load_checkpoint
    variants={f'starir_lf_{arm}':arm for arm in ARMS}
    for key in variants:shared.MODEL_MODULES[key]='experiments.starir_local_frequency.model'

    def build(variant,**kwargs):
        if variant not in variants:return original_build(variant,**kwargs)
        model=StarIR(variants[variant]);model.set_audit_mode(audit.intervention)
        return model

    def protocol(args,variant):
        result=original_protocol(args,variant)
        result['starir_local_frequency_source_sha256']=source_digest()
        result['padding']='right/bottom replicate to multiple32, then unpad'
        result['intervention']=audit.intervention
        return result

    def load(path):
        payload=original_load(path)
        hp=payload.get('hyper_parameters',{})
        if hp.get('model_variant') not in variants:raise RuntimeError('Not a full-StarIR study checkpoint')
        cfg=hp['configuration']
        if cfg['fingerprint']!=protocol_digest({k:v for k,v in cfg.items() if k!='fingerprint'}):
            raise RuntimeError('Checkpoint recipe integrity failure')
        if cfg['source_sha256']!=source_digest():raise RuntimeError('Checkpoint model/study code differs')
        if hp['model_variant']!='starir_lf_'+cfg['arm']:raise RuntimeError('Checkpoint arm mismatch')
        return payload

    shared.build_model,shared.evaluation_protocol,shared.load_checkpoint=build,protocol,load
    try:shared.main()
    finally:
        shared.build_model,shared.evaluation_protocol,shared.load_checkpoint=original_build,original_protocol,original_load
        sys.argv=previous_argv


if __name__=='__main__':main()
