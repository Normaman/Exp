"""Native stage-reconstruction tests: FP32 RGB, saved PNGs, resumable."""
import argparse
from pathlib import Path
from .runtime import register,load_payload,validate_configuration,native_checkpoint,source_digest


def main():
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--ckpt',type=Path,required=True)
    args,_=parser.parse_known_args();payload=load_payload(args.ckpt)
    cfg=payload.get('hyper_parameters',{}).get('study_configuration',{})
    validate_configuration(cfg);native_checkpoint(args.ckpt,cfg);register()
    import evaluate_experiment as shared
    original=shared.evaluation_protocol
    def protocol(options,variant):
        result=original(options,variant)
        result.update(stage_adaptir_version=cfg['version'],stage_adaptir_source_sha256=source_digest(),
                      stage_adaptir_arm=cfg['arm'],stage_adaptir_scope=cfg['adaptation'])
        return result
    shared.evaluation_protocol=protocol
    try:shared.main()
    finally:shared.evaluation_protocol=original


if __name__=='__main__':main()
