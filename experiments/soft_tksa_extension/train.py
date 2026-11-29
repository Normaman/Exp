"""Run only through the explicit offline extension launcher."""
import argparse
from pathlib import Path
import torch

from experiments.soft_tksa_extension.run import validate_provenance
from experiments.soft_tksa.train import main as parent_main


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--resume',type=Path,required=True)
    args,_=parser.parse_known_args()
    checkpoint=torch.load(args.resume,map_location='cpu',weights_only=False,mmap=True)
    if 'extension' not in checkpoint['hyper_parameters']['joint_configuration']:
        raise RuntimeError('Use the prepared extension checkpoint')
    validate_provenance(checkpoint)
    del checkpoint
    parent_main()


if __name__=='__main__':
    main()
