"""Synthetic CPU initialization check against the actual common checkpoint.

No dataset training or checkpoint update. --device cuda is opt-in.
"""

import argparse
import gc
from pathlib import Path

import torch

from train_experiment import load_model_weights
from utils.cart_backbone_scope import cart_backbone_trainable
from utils.evaluation_progress import atomic_json
from .model import AdaIR, ARMS
from .run import initial_variant, parser as suite_parser
from .runtime import setup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=suite_parser().parse_args([]).init_backbone)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    if args.size < 16 or args.size % 8 or args.threads < 1:
        raise ValueError("Use size >=16 divisible by eight and positive threads")
    setup()
    torch.set_num_threads(args.threads)
    from utils.model_factory import build_model
    state = load_model_weights(args.ckpt)
    reference = build_model(initial_variant(args.ckpt)).to(args.device).eval()
    reference.load_state_dict(state, strict=True)
    image = torch.rand(1, 3, args.size, args.size, device=args.device,
                       generator=torch.Generator(device=args.device).manual_seed(37))
    with torch.inference_mode():
        expected = reference(image).clone()
    del reference
    results = []
    for arm in ARMS:
        model = AdaIR(configuration=f"band_residual_{arm}").to(args.device).eval()
        model.load_state_dict(state, strict=False)
        with torch.inference_mode():
            output = model(image)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(cart_backbone_trainable(name, "decoder_latent")
                                     or model.is_adapter_parameter(name) or model.is_frequency_parameter(name))
            if model.is_permanently_frozen_parameter(name):
                parameter.requires_grad_(False)
        row = dict(arm=arm, size=args.size, device=args.device,
            max_abs_initial_error=float((output-expected).abs().max()),
            parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            new_parameters=sum(p.numel() for n, p in model.named_parameters() if model.is_adapter_parameter(n)))
        print(row, flush=True)
        results.append(row)
        del model, output
        gc.collect()
    if args.output:
        atomic_json(args.output, dict(checkpoint=str(args.ckpt.resolve()), checks=results))


if __name__ == "__main__":
    main()
