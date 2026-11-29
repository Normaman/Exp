import argparse
from pathlib import Path
import torch
from .runtime import register,source_digest


def main():
    import evaluate_experiment as shared
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--ckpt',type=Path,required=True)
    args,_=p.parse_known_args();cp=torch.load(args.ckpt,map_location='cpu',weights_only=False,mmap=True)
    hp=cp['hyper_parameters'];cfg=hp.get('study_configuration',{})
    if hp.get('decoder_tksa20_version')!=1 or int(cp['state_dict'].get('net._decoder_tksa20_version',0))!=1:
        raise RuntimeError('Need a complete20-layer TKSA checkpoint')
    if cfg.get('source_sha256')!=source_digest():raise RuntimeError('Evaluator source differs from training')
    if float(cp['state_dict']['net._multiscale_progress'])!=1.:raise RuntimeError('Final testing requires full sparse progress')
    register();previous=shared.evaluation_protocol
    def protocol(args,variant):
        result=previous(args,variant);result['decoder_tksa20_source_sha256']=source_digest();return result
    shared.evaluation_protocol=protocol
    try:shared.main()
    finally:shared.evaluation_protocol=previous


if __name__=='__main__':main()
