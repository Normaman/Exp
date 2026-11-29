"""Evaluate raised-LR continuation checkpoints, never the original recipe loader."""
import argparse
from pathlib import Path
from experiments.bottleneck_afem.runtime import register
from .runtime import load_payload, validate_configuration, native_checkpoint, source_digest


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--ckpt', type=Path, required=True)
    args, _ = parser.parse_known_args()
    payload = load_payload(args.ckpt)
    cfg = payload.get('hyper_parameters', {}).get('study_configuration', {})
    validate_configuration(cfg); native_checkpoint(args.ckpt, cfg); register()
    import evaluate_experiment as shared
    previous = shared.evaluation_protocol
    def protocol(options, variant):
        value = previous(options, variant)
        value.update(bottleneck_afem_continue_version=cfg['continuation_version'],
                     continuation_source_sha256=source_digest(),
                     continuation_start_epoch=cfg['continuation_start_epoch'])
        return value
    shared.evaluation_protocol = protocol
    try:
        shared.main()
    finally:
        shared.evaluation_protocol = previous


if __name__ == '__main__':
    main()
