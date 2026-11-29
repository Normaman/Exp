"""Native standard RGB FP32 evaluation, with saved images and resumable tasks."""
import argparse
from pathlib import Path
from .runtime import register,load_payload,validate_configuration,native_checkpoint,source_digest


def main():
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--ckpt',type=Path,required=True)
    args,_=parser.parse_known_args();payload=load_payload(args.ckpt)
    cfg=payload.get('hyper_parameters',{}).get('study_configuration',{})
    validate_configuration(cfg);native_checkpoint(args.ckpt,cfg);register()
    import evaluate_experiment as shared
    previous=shared.evaluation_protocol
    def protocol(options,variant):
        result=previous(options,variant)
        result.update(adaptive_kernel_version=cfg['version'],adaptive_kernel_source_sha256=source_digest(),
                      adaptive_kernel_arm=cfg['arm'],adaptive_kernel_target=cfg['target'])
        return result
    shared.evaluation_protocol=protocol
    try:shared.main()
    finally:shared.evaluation_protocol=previous


if __name__=='__main__':main()
