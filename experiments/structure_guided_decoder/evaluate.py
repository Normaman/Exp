"""Opt-in native checkpoint evaluation; standard RGB FP32 metrics + PNGs."""
import argparse
from pathlib import Path
from utils.evaluation_progress import protocol_digest
from .runtime import register,load_payload,source_digest,native_checkpoint
from .model import VERSION


def main():
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--ckpt',type=Path,required=True)
    args,_=parser.parse_known_args();payload=load_payload(args.ckpt)
    cfg=payload.get('hyper_parameters',{}).get('study_configuration',{})
    if (cfg.get('source_sha256')!=source_digest() or cfg.get('version')!=VERSION
            or cfg.get('study_fingerprint')!=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})):
        raise RuntimeError('Evaluation requires unchanged native structure-guided code/checkpoint')
    native_checkpoint(args.ckpt,cfg)
    register()
    import evaluate_experiment as shared
    previous=shared.evaluation_protocol
    def protocol(options,variant):
        result=previous(options,variant)
        result.update(structure_decoder_source_sha256=source_digest(),structure_decoder_version=VERSION,
                      structure_decoder_arm=cfg['arm'],structure_weight=cfg['structure_weight'])
        return result
    shared.evaluation_protocol=protocol
    try:shared.main()
    finally:shared.evaluation_protocol=previous


if __name__=='__main__':main()
