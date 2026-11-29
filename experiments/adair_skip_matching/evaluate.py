"""Strict native checkpoints, unchanged standard RGB metrics, saved PNGs."""
import argparse
import sys
import evaluate_experiment as shared

from .model import AdaIR, ARMS, AUDIT_MODES
from .runtime import check, source_digest, native_checkpoint, require_full_migration, MODEL_KEYS


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--intervention", choices=AUDIT_MODES, default="native")
    audit, remaining = parser.parse_known_args()
    previous_argv = sys.argv
    original_build, original_load, original_protocol = shared.build_model, shared.load_checkpoint, shared.evaluation_protocol
    variants = {"cart_ablation_adair_skip_" + arm: arm for arm in ARMS}
    previous_modules = {key: shared.MODEL_MODULES.get(key) for key in variants}
    for key in variants:
        shared.MODEL_MODULES[key] = "experiments.adair_skip_matching.model"
    loaded_cfg = {}
    sys.argv = [sys.argv[0], *remaining]

    def load(path):
        payload = original_load(path)
        hp = payload.get("hyper_parameters", {})
        if hp.get("model_variant") not in variants:
            raise RuntimeError("Expected a native AdaIR skip-matching checkpoint")
        cfg = hp["study_configuration"]
        check(cfg, training=False)
        if hp["model_variant"] != "cart_ablation_adair_skip_" + cfg["arm"]:
            raise RuntimeError("Checkpoint arm mismatch")
        native_checkpoint(path, cfg)
        require_full_migration(payload, cfg)
        loaded_cfg.update(cfg)
        return payload

    def build(variant, **kwargs):
        if variant not in variants:
            return original_build(variant, **kwargs)
        model = AdaIR(configuration="adair_skip_"+loaded_cfg["arm"], **{k:loaded_cfg[k] for k in MODEL_KEYS})
        model.set_skip_audit_mode(audit.intervention)
        return model

    def protocol(args, variant):
        result = original_protocol(args, variant)
        result["adair_skip_matching_source_sha256"] = source_digest()
        result["retained_backbone"] = "AdaIR native RFEM+AFEM, soft bands/TKSA/Star encoder retained; original evaluation padding"
        result["intervention"] = audit.intervention
        return result

    shared.build_model, shared.load_checkpoint, shared.evaluation_protocol = build, load, protocol
    try:
        shared.main()
    finally:
        shared.build_model, shared.load_checkpoint, shared.evaluation_protocol = original_build, original_load, original_protocol
        sys.argv = previous_argv
        for key, value in previous_modules.items():
            if value is None:
                shared.MODEL_MODULES.pop(key, None)
            else:
                shared.MODEL_MODULES[key] = value


if __name__ == "__main__":
    main()
