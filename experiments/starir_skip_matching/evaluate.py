"""Strict native checkpoints, unchanged standard RGB metrics, saved PNGs."""
import argparse
import sys
import evaluate_experiment as shared

from .model import StarIR, ARMS, AUDIT_MODES
from .runtime import check, source_digest
from evaluate_experiment import clean_state_dict


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--intervention", choices=AUDIT_MODES, default="native")
    audit, remaining = parser.parse_known_args()
    previous_argv = sys.argv
    original_build, original_load, original_protocol = shared.build_model, shared.load_checkpoint, shared.evaluation_protocol
    variants = {"starir_skip_" + arm: arm for arm in ARMS}
    previous_modules = {key: shared.MODEL_MODULES.get(key) for key in variants}
    for key in variants:
        shared.MODEL_MODULES[key] = "experiments.starir_skip_matching.model"
    loaded_cfg = {}
    sys.argv = [sys.argv[0], *remaining]

    def load(path):
        payload = original_load(path)
        hp = payload.get("hyper_parameters", {})
        if hp.get("model_variant") not in variants:
            raise RuntimeError("Expected a native StarIR skip-matching checkpoint")
        cfg = hp["configuration"]
        check(cfg, training=False)
        if hp["model_variant"] != "starir_skip_" + cfg["arm"]:
            raise RuntimeError("Checkpoint arm mismatch")
        if cfg["arm"] != "baseline":
            state = clean_state_dict(payload)
            if any(float(state.get(name + ".fusion_progress", -1)) != 1. for name in ("fuse1", "fuse2")):
                raise RuntimeError("Incomplete skip migration; do not test a transient bridge as the proposed model")
        loaded_cfg.update(cfg)
        return payload

    def build(variant, **kwargs):
        if variant not in variants:
            return original_build(variant, **kwargs)
        model = StarIR(loaded_cfg["arm"], **{k: loaded_cfg[k] for k in ("groups", "descriptor_dim", "kernel_size", "row_chunk", "center_bias", "compatibility_weight")})
        model.set_audit_mode(audit.intervention)
        return model

    def protocol(args, variant):
        result = original_protocol(args, variant)
        result["starir_skip_matching_source_sha256"] = source_digest()
        result["padding"] = "right/bottom replicate to multiple32, then unpad"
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
