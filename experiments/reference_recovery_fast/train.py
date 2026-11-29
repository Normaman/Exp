import argparse
from pathlib import Path
import torch

from experiments.reference_recovery import train as parent
from .engine import FastReferenceExperiment
from .execution import fast_execution
from .run import validate_provenance
from .callbacks import BalancedCheckpointResume


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--resume',type=Path,required=True)
    args,_=p.parse_known_args()
    payload=torch.load(args.resume,map_location='cpu',weights_only=False,mmap=True)
    validate_provenance(payload)
    if 'fast_continuation' not in payload['hyper_parameters']['study_configuration']:
        raise RuntimeError('Use the prepared fast-continuation checkpoint')
    del payload
    import train_experiment as shared
    previous=parent.ReferenceExperiment;parent.ReferenceExperiment=FastReferenceExperiment
    old_callback=shared.CompactCheckpointResume
    shared.CompactCheckpointResume=BalancedCheckpointResume
    try:
        with fast_execution():parent.main()
    finally:
        parent.ReferenceExperiment=previous
        shared.CompactCheckpointResume=old_callback


if __name__=='__main__':main()
