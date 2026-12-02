"""Full-backbone trainability and first-backward checks around native resume."""
import argparse
import json
from pathlib import Path

from utils.cart_backbone_scope import ENCODER_PREFIXES


def audit_trainability(module):
    if module.hparams.cart_backbone_scope != "all":
        raise RuntimeError("Full-backbone training requires explicit scope=all")
    trainable = frozen = encoder = 0
    for name, p in module.net.named_parameters():
        permanent = module.net.is_permanently_frozen_parameter(name)
        if p.requires_grad == permanent:
            raise RuntimeError(f"Unexpected trainability: {name}")
        if p.requires_grad:
            trainable += p.numel()
            if name.startswith(ENCODER_PREFIXES):
                encoder += p.numel()
        else:
            frozen += p.numel()
    if not encoder:
        raise RuntimeError("No encoder parameters were unfrozen")
    return dict(trainable_parameters=trainable, frozen_fixed_cutoff_parameters=frozen,
                trainable_encoder_latent_parameters=encoder)


def audit_encoder_gradients(net):
    report = {}
    for prefix in ("patch_embed.", "encoder_level1.", "encoder_level2.", "encoder_level3."):
        grads = [p.grad for n, p in net.named_parameters() if n.startswith(prefix) and p.requires_grad]
        live = [g for g in grads if g is not None]
        if not live:
            raise RuntimeError(f"No backward gradient reached {prefix}")
        value = sum(float(g.detach().abs().sum()) for g in live)
        if not 0 < value < float("inf"):
            raise RuntimeError(f"Zero/nonfinite encoder gradient at {prefix}: {value}")
        report[prefix] = value
    return report


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--continuation-config", type=Path, required=True)
    args, _ = p.parse_known_args()
    cfg = json.loads(args.continuation_config.read_text())
    if not cfg.get("full_unfreeze") or cfg["source_recipe"]["backbone_scope"] != "all":
        raise RuntimeError("Expected a full-backbone-unfreeze phase")
    import train_experiment as shared
    from . import adaptation_train
    original = shared.AdaIRExperiment

    class FullExperiment(original):
        def on_train_start(self):
            super().on_train_start()
            report = audit_trainability(self)
            optimizer_ids = {id(p) for g in self.trainer.optimizers[0].param_groups for p in g["params"]}
            if any(p.requires_grad and id(p) not in optimizer_ids for p in self.net.parameters()):
                raise RuntimeError("A trainable parameter is missing from restored Adam")
            print("FULL unfreeze verified: " + json.dumps(report), flush=True)
            self._encoder_gradient_checked = False

        def on_after_backward(self):
            super().on_after_backward()
            if not self._encoder_gradient_checked:
                print("Encoder backward verified (first microbatch gradient L1 sums): " +
                      json.dumps(audit_encoder_gradients(self.net)), flush=True)
                self._encoder_gradient_checked = True

    try:
        shared.AdaIRExperiment = FullExperiment
        adaptation_train.main()
    finally:
        shared.AdaIRExperiment = original


if __name__ == "__main__":
    main()
