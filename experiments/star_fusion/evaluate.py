from pathlib import Path
import argparse
import torch
from .runtime import register,source_digest
from .model import TARGET


def main():
    import evaluate_experiment as shared
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--ckpt',type=Path,required=True)
    args,_=parser.parse_known_args()
    payload=torch.load(args.ckpt,map_location='cpu',weights_only=False,mmap=True)
    hp=payload.get('hyper_parameters',{})
    if hp.get('star_fusion_version')!=1:raise RuntimeError('Not a Star-fusion checkpoint')
    cfg=hp['study_configuration']
    if cfg['arm']!='original' and float(payload['state_dict']['net.'+TARGET+'.replacement_progress'])!=1.:
        raise RuntimeError('Final testing requires a fully replaced checkpoint, not a migration mixture')
    if cfg.get('source_sha256')!=source_digest():
        raise RuntimeError('Training implementation differs from the current Star-fusion evaluator')
    del payload
    previous=shared.evaluation_protocol
    def protocol(args,variant):
        result=previous(args,variant);result['star_fusion_source_sha256']=source_digest();return result
    register();shared.evaluation_protocol=protocol
    try:shared.main()
    finally:shared.evaluation_protocol=previous


if __name__=='__main__':main()
