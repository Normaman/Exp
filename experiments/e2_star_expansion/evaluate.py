"""Full benchmark evaluation, independent of fitting and training."""
import argparse
from pathlib import Path
import torch
from .runtime import register, source_digest, VARIANTS


def main():
    import evaluate_experiment as shared
    p = argparse.ArgumentParser(add_help=False); p.add_argument('--ckpt',type=Path,required=True)
    args,_ = p.parse_known_args()
    cp = torch.load(args.ckpt,map_location='cpu',weights_only=False,mmap=True)
    hp = cp['hyper_parameters']; cfg = hp.get('study_configuration',{})
    if (hp.get('e2_expansion_version') != 1 or cfg.get('source_sha256') != source_digest()
            or hp.get('model_variant') != VARIANTS.get(cfg.get('arm'))):
        raise RuntimeError('Wrong expansion checkpoint/code version')
    register(); previous = shared.evaluation_protocol
    def protocol(args,variant):
        result = previous(args,variant); result['e2_expansion_source_sha256'] = source_digest(); return result
    shared.evaluation_protocol = protocol
    try:
        shared.main()
    finally:
        shared.evaluation_protocol = previous


if __name__ == '__main__':
    main()
