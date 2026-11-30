"""Evaluate a native Fre-synthesis checkpoint with the shared RGB protocol."""
import argparse
from pathlib import Path
import sys

import evaluate_experiment as shared

from .model import AdaIR, ARMS
from .runtime import code_digest, native_checkpoint


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--intervention', choices=('native', 'off', 'shuffle'), default='native')
    parser.add_argument('--intervention-scales', nargs='+', type=int, choices=(1, 2, 3), default=[1, 2, 3])
    audit, remaining = parser.parse_known_args()
    if not any(x == '--result-name' or x.startswith('--result-name=') for x in remaining):
        probe = argparse.ArgumentParser(add_help=False)
        probe.add_argument('--ckpt', type=Path)
        parsed, _ = probe.parse_known_args(remaining)
        if parsed.ckpt:
            remaining += ['--result-name',
                f'{parsed.ckpt.parent.name}-{parsed.ckpt.stem}-{audit.intervention}-fre'
                + ''.join(map(str, audit.intervention_scales))]
    if not any(x == '--denoise-sigmas' or x.startswith('--denoise-sigmas=') for x in remaining):
        remaining += ['--denoise-sigmas', '25']
    variants = {'fre_synthesis_' + arm: arm for arm in ARMS}
    original = shared.build_model, shared.load_checkpoint, shared.evaluation_protocol
    old_modules = {key: shared.MODEL_MODULES.get(key) for key in variants}
    old_argv, cfg = sys.argv, {}

    def load(path):
        payload, recorded = native_checkpoint(path)
        cfg.update(recorded)
        return payload

    def build(variant, **kwargs):
        if cfg.get('model_variant') != variant:
            raise RuntimeError('Native Fre-synthesis checkpoint/model mismatch')
        net = AdaIR(arm=cfg['arm'])
        if audit.intervention != 'native':
            if cfg['arm'] != 'synthesis':
                raise ValueError('Local correction intervention is only available for the synthesis arm')
            net.set_intervention(audit.intervention, audit.intervention_scales)
        return net

    def protocol(args, variant):
        result = original[2](args, variant)
        result.update(fre_synthesis_code_sha256=code_digest(),
                      training_fingerprint=cfg['fingerprint'],
                      intervention=audit.intervention,
                      intervention_scales=audit.intervention_scales)
        return result

    try:
        for key in variants:
            shared.MODEL_MODULES[key] = 'experiments.fre_synthesis.model'
        shared.build_model, shared.load_checkpoint, shared.evaluation_protocol = build, load, protocol
        sys.argv = [sys.argv[0], *remaining]
        shared.main()
    finally:
        shared.build_model, shared.load_checkpoint, shared.evaluation_protocol = original
        sys.argv = old_argv
        for key, value in old_modules.items():
            if value is None:
                shared.MODEL_MODULES.pop(key, None)
            else:
                shared.MODEL_MODULES[key] = value


if __name__ == '__main__':
    main()
