from pathlib import Path
import argparse
import torch
from .runtime import register,source_digest


def main():
    import evaluate_experiment as shared
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--ckpt',type=Path,required=True)
    args,_=p.parse_known_args();cp=torch.load(args.ckpt,map_location='cpu',weights_only=False,mmap=True)
    hp=cp['hyper_parameters'];cfg=hp.get('study_configuration',{})
    if hp.get('invariant_encoder_version')!=1 or cfg.get('source_sha256')!=source_digest():raise RuntimeError('Wrong checkpoint/source version')
    if float(cp['state_dict']['net._encoder_progress'])!=1.:raise RuntimeError('Test fully migrated fusion checkpoints only')
    register();old=shared.evaluation_protocol
    def protocol(args,variant):
        result=old(args,variant);result['invariant_encoder_source_sha256']=source_digest();return result
    shared.evaluation_protocol=protocol
    try:shared.main()
    finally:shared.evaluation_protocol=old


if __name__=='__main__':main()
