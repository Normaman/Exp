import argparse
from pathlib import Path
import torch
from .runtime import register,source_digest


def main():
    import evaluate_experiment as shared
    p = argparse.ArgumentParser(add_help=False); p.add_argument('--ckpt',type=Path,required=True)
    args,_ = p.parse_known_args()
    cp = torch.load(args.ckpt,map_location='cpu',weights_only=False,mmap=True)
    if (cp['hyper_parameters'].get('star_three_scale_version') != 1
            or cp['hyper_parameters'].get('study_configuration',{}).get('source_sha256') != source_digest()
            or int(cp['state_dict'].get('net._star_three_scale_version',0)) != 1):
        raise RuntimeError('Wrong three-scale checkpoint/source version')
    register(); previous = shared.evaluation_protocol
    def protocol(args,variant):
        result = previous(args,variant); result['star_three_scale_source_sha256'] = source_digest(); return result
    shared.evaluation_protocol = protocol
    try:
        shared.main()
    finally:
        shared.evaluation_protocol = previous


if __name__ == '__main__':
    main()
