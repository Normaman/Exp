import argparse
from pathlib import Path
import torch
from .runtime import register,source_digest
from .losses import ARMS


def main():
    import evaluate_experiment as shared
    p = argparse.ArgumentParser(add_help=False);p.add_argument('--ckpt',type=Path,required=True)
    args,_ = p.parse_known_args();cp = torch.load(args.ckpt,map_location='cpu',weights_only=False,mmap=True)
    hp = cp['hyper_parameters']
    if (hp.get('frequency_loss_version') != 1
            or hp.get('study_configuration',{}).get('source_sha256') != source_digest()
            or hp.get('study_configuration',{}).get('arm') not in ARMS
            or int(cp['state_dict'].get('net._star_transfer_arm',-1)) != 3):
        raise RuntimeError('Wrong loss study checkpoint/source')
    register(); previous = shared.evaluation_protocol
    def protocol(args,variant):
        value = previous(args,variant)
        value['frequency_loss_source_sha256'] = source_digest()
        value['frequency_loss_arm'] = hp['study_configuration']['arm']
        return value
    shared.evaluation_protocol = protocol
    try:shared.main()
    finally:shared.evaluation_protocol = previous


if __name__ == '__main__':main()
