"""Evaluate the trusted AFEM carrier export, whose metadata omits model_variant.

Only supplies the explicitly verified architecture name in memory so the shared
evaluator performs STRICT tensor loading. Does not rewrite/export any weights.
"""
from pathlib import Path

import evaluate_experiment as shared
from experiments.bottleneck_afem.runtime import register
from utils.evaluation_progress import file_digest


def main():
    register()
    variant = 'cart_ablation_bottleneck_afem_rfem_afem'
    original_load = shared.load_checkpoint
    original_protocol = shared.evaluation_protocol

    def load(path):
        if file_digest(Path(path)) != 'e5d0973dbd2978b7f107c0f631513d5191a354044e9ea6ecbed2adaccc4a69b5':
            raise RuntimeError('Only the verified AFEM best26 export is supported')
        payload = original_load(path)
        if 'state_dict' not in payload or 'provenance' not in payload:
            raise RuntimeError('Expected trusted source export')
        payload = dict(payload)
        payload['hyper_parameters'] = dict(model_variant=variant)
        return payload

    def protocol(args, model_variant):
        return dict(original_protocol(args, model_variant),
                    afem_export_architecture_explicitly_declared=True,
                    afem_export_evaluator_sha256=file_digest(Path(__file__)))

    try:
        shared.load_checkpoint = load
        shared.evaluation_protocol = protocol
        shared.main()
    finally:
        shared.load_checkpoint = original_load
        shared.evaluation_protocol = original_protocol


if __name__ == '__main__':
    main()
