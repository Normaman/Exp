"""Synthetic-only official migration, initialization, gradients and timing.

No dataset is read and no model weights are saved. CPU32 is the default.
CUDA checks refuse to overlap an existing project training/evaluation process.
"""

import argparse
import gc
import json
from pathlib import Path
import time

import torch

from train_experiment import load_model_weights
from utils.cart_backbone_scope import cart_backbone_trainable, is_cart_main_backbone_parameter
from utils.evaluation_progress import atomic_json
from .model import AdaIR, ARMS, SCOPES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt/adair5d.ckpt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--scales", choices=SCOPES, default="fre3")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.size < 16 or args.size % 8 or min(args.batch_size, args.cycles) < 1:
        raise ValueError("Use positive batch/cycles and size>=16 divisible by eight")
    if args.device == "cuda":
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(71)
    device = torch.device(args.device)
    image = torch.rand(args.batch_size, 3, args.size, args.size, device=device)
    target = torch.rand_like(image)
    state = load_model_weights(args.ckpt)
    results = []
    for arm in args.arms:
        torch.manual_seed(20261013)
        model = AdaIR(configuration=f"wavelet_{args.scales}_{arm}").to(device).eval()
        report = model.load_state_dict(state, strict=False)
        with torch.inference_mode():
            initial = model(image)
            assert torch.isfinite(initial).all()
            # Direct bypass is the expected initialization of EVERY new arm.
            with model.intervene("zero_update"):
                identity = model(image)
            if arm not in {"control", "identity"}:
                torch.testing.assert_close(initial, identity, rtol=0, atol=0)
        del initial, identity
        groups = {"new": [], "backbone": [], "frequency": []}
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(cart_backbone_trainable(name, "decoder_latent")
                                     or model.is_adapter_parameter(name) or model.is_frequency_parameter(name))
            if model.is_permanently_frozen_parameter(name):
                parameter.requires_grad_(False)
            if parameter.requires_grad:
                group = ("new" if model.is_adapter_parameter(name) else
                         "backbone" if is_cart_main_backbone_parameter(name) else "frequency")
                groups[group].append(parameter)
        optimizer = torch.optim.AdamW([dict(params=params, lr={"new": 5e-5, "backbone": 5e-7,
            "frequency": 1e-6}[name]) for name, params in groups.items() if params])
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        for step in range(args.cycles):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16 if args.device == "cuda" else torch.bfloat16):
                output = model(image)
                loss = torch.nn.functional.l1_loss(output.float(), target.float())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            assert torch.isfinite(loss)
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            if arm not in {"control", "identity"}:
                for scale in model.scales:
                    module = getattr(model, scale)
                    assert module.output.weight.grad.norm() > 0
                    if step and module.dynamic:
                        assert module.aggregate.weight.grad.norm() > 0
            scaler.step(optimizer)
            scaler.update()
        if args.device == "cuda":
            torch.cuda.synchronize()
        item = dict(arm=arm, scope=args.scales, kind="synthetic_only", missing_tensors=len(report.missing_keys),
            total_parameters=sum(p.numel() for p in model.parameters()),
            new_parameters=sum(p.numel() for name, p in model.named_parameters() if model.is_adapter_parameter(name)),
            seconds_per_step=(time.perf_counter() - started) / args.cycles,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None)
        results.append(item)
        print(json.dumps(item), flush=True)
        groups.clear()
        del model, optimizer, scaler, output, loss
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if args.output:
        atomic_json(args.output, dict(device=str(device), size=args.size, batch_size=args.batch_size,
                                     cycles=args.cycles, results=results))


if __name__ == "__main__":
    main()
