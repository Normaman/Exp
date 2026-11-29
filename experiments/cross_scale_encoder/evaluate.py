import argparse
from pathlib import Path
import torch
from .runtime import register,source_digest


def main():
    import evaluate_experiment as shared
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--ckpt',type=Path,required=True)
    args,_=parser.parse_known_args()
    payload=torch.load(args.ckpt,map_location='cpu',weights_only=False,mmap=True)
    hp=payload.get('hyper_parameters',{})
    if hp.get('cross_scale_encoder_version')!=1 or hp.get('study_configuration',{}).get('source_sha256')!=source_digest():
        raise RuntimeError('Wrong checkpoint or changed cross-scale-encoder implementation')
    del payload
    previous=shared.evaluation_protocol
    def protocol(args,variant):
        result=previous(args,variant);result['cross_scale_encoder_source_sha256']=source_digest();return result
    register();shared.evaluation_protocol=protocol
    try:shared.main()
    finally:shared.evaluation_protocol=previous


if __name__=='__main__':main()
