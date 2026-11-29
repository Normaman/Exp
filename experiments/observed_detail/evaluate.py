"""Strict native model evaluation through the unchanged standard test runner."""
import argparse
import sys
import evaluate_experiment as shared
from .model import AdaIR, ARMS, PREFIX
from .operators import AUDITS
from .runtime import check, native_checkpoint, source_digest


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--intervention', choices=AUDITS, default='native')
    audit, remaining = p.parse_known_args()
    variants = {'cart_ablation_'+PREFIX+arm:arm for arm in ARMS}
    previous_argv = sys.argv
    originals = shared.build_model, shared.load_checkpoint, shared.evaluation_protocol
    previous_modules = {key:shared.MODEL_MODULES.get(key) for key in variants}
    for key in variants: shared.MODEL_MODULES[key] = 'experiments.observed_detail.model'
    loaded = {}
    def load(path):
        payload = originals[1](path)
        hp = payload.get('hyper_parameters', {})
        if hp.get('model_variant') not in variants: raise RuntimeError('Native observed-detail checkpoint required')
        cfg = hp['study_configuration']; check(cfg, training=False)
        if hp['model_variant'] != 'cart_ablation_'+PREFIX+cfg['arm']: raise RuntimeError('Arm mismatch')
        native_checkpoint(path, cfg); loaded.update(cfg)
        return payload
    def build(variant, **kwargs):
        if variant not in variants: return originals[0](variant, **kwargs)
        net = AdaIR(configuration=PREFIX+loaded['arm'], width=loaded['width'])
        net.set_detail_audit(audit.intervention)
        return net
    def protocol(args, variant):
        result = originals[2](args, variant)
        result.update(observed_detail_source_sha256=source_digest(), intervention=audit.intervention,
            blind_inference=True, gt_or_task_condition=False)
        return result
    sys.argv = [sys.argv[0], *remaining]
    shared.build_model, shared.load_checkpoint, shared.evaluation_protocol = build, load, protocol
    try: shared.main()
    finally:
        shared.build_model, shared.load_checkpoint, shared.evaluation_protocol = originals
        sys.argv = previous_argv
        for key, value in previous_modules.items():
            if value is None: shared.MODEL_MODULES.pop(key, None)
            else: shared.MODEL_MODULES[key] = value


if __name__ == '__main__': main()
