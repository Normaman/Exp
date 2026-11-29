"""Native GT-joint adaptation evaluation, full five-task tests with PNGs."""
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
        result.update(stage_adaptir_joint_version=cfg['version'],joint_source_sha256=source_digest(),
                      joint_arm=cfg['arm'],joint_fit_initial_step=cfg['fit_selected_step'])
        return result
    shared.evaluation_protocol=protocol
    try:shared.main()
    finally:shared.evaluation_protocol=original


if __name__=='__main__':main()
