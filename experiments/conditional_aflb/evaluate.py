"""Native A--F checkpoints, unchanged project RGB/noise/test image protocol.

No test-set selection. Defaults to sigma25 for the five-task main table;
--denoise-sigmas15 25 50 is an explicitly separate extended report. Full
GoPro by default. Do not pass --max-images for a paper's full benchmark.
"""
import argparse
import sys
import evaluate_experiment as shared
from .model import AdaIR,ARMS
from .operators import AUDITS
from .runtime import code_digest,validate_payload


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--intervention',choices=AUDITS,default='native')
    audit,remaining=parser.parse_known_args()
    if not any(arg=='--denoise-sigmas' or arg.startswith('--denoise-sigmas=') for arg in remaining):
        remaining.extend(['--denoise-sigmas','25'])
    variants={'conditional_aflb_'+arm:arm for arm in ARMS}
    originals=shared.build_model,shared.load_checkpoint,shared.evaluation_protocol
    previous_modules={key:shared.MODEL_MODULES.get(key) for key in variants}
    previous_argv=sys.argv;loaded={}

    def load(path):
        payload=originals[1](path);_,cfg=validate_payload(payload)
        loaded.update(cfg);return payload

    def build(variant,**kwargs):
        if variant not in variants:raise RuntimeError('Use this evaluator only for native conditional-AFLB checkpoints')
        if loaded.get('model_variant')!=variant:raise RuntimeError('Explicit variant must match native checkpoint')
        model=AdaIR(arm=loaded['arm'],max_width=loaded['max_width'],window=loaded['window'],
                    row_chunk=loaded['row_chunk'])
        model.set_intervention(audit.intervention);return model

    def protocol(args,variant):
        result=originals[2](args,variant)
        result.update(conditional_aflb_code_sha256=code_digest(),intervention=audit.intervention,
                      training_fingerprint=loaded['fingerprint'],no_GT_or_task_at_inference=True)
        return result

    try:
        for key in variants:shared.MODEL_MODULES[key]='experiments.conditional_aflb.model'
        shared.build_model,shared.load_checkpoint,shared.evaluation_protocol=build,load,protocol
        sys.argv=[sys.argv[0],*remaining];shared.main()
    finally:
        shared.build_model,shared.load_checkpoint,shared.evaluation_protocol=originals
        sys.argv=previous_argv
        for key,value in previous_modules.items():
            if value is None:shared.MODEL_MODULES.pop(key,None)
            else:shared.MODEL_MODULES[key]=value


if __name__=='__main__':main()
