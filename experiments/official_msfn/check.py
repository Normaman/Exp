"""Synthetic-only migration, gradients and memory check; no training data.

Example: python -m experiments.official_msfn.check --device cuda --size 192
Defaults to CPU and small images. Two synthetic optimizer steps verify finite
gradients and AdamW state; nothing is trained on the project dataset or saved.
--output optionally records diagnostics JSON, never model weights.
"""

import argparse
import gc
import json
from pathlib import Path
import time

import torch

from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from .train import lr_factor
from train_experiment import load_model_weights
from utils.cart_backbone_scope import cart_backbone_trainable, is_cart_main_backbone_parameter
from utils.evaluation_progress import atomic_json
from .model import AdaIR, ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt/adair5d.ckpt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.size < 16 or args.size % 8 or min(args.batch_size, args.accumulation, args.cycles) < 1:
        raise ValueError("Use size>=16 divisible by 8 and positive counts")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    state = load_model_weights(args.ckpt)
    torch.manual_seed(57)
    image = torch.rand(args.batch_size, 3, args.size, args.size, device=device)
    target = torch.rand_like(image)
    reference = FrequencyAdaIR(configuration="frequency_fixed").to(device).eval().requires_grad_(False)
    reference.load_state_dict(state, strict=False)
    with torch.inference_mode():
        expected = reference(image).clone()
    results = []
    for arm in args.arms:
        torch.manual_seed(20261013)
        model = AdaIR(configuration=f"official_msfn_{arm}").to(device).eval()
        report = model.load_state_dict(state, strict=False)
        with torch.inference_mode():
            actual = model(image)
            difference = float((actual - expected).abs().max())
            assert torch.isfinite(actual).all()
            if arm == "control":
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        del actual
        groups = {"shared": [], "new": [], "backbone": []}
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(cart_backbone_trainable(name, "decoder_latent")
                or model.is_adapter_parameter(name) or model.is_frequency_parameter(name))
            if model.is_permanently_frozen_parameter(name):
                parameter.requires_grad_(False)
            if parameter.requires_grad:
                group = ("new" if model.is_adapter_parameter(name) else
                         "backbone" if is_cart_main_backbone_parameter(name) else "shared")
                groups[group].append(parameter)
        optimizer = torch.optim.AdamW([dict(params=params, lr={"shared": 1e-6, "new": 5e-5,
            "backbone": 5e-7}[name]) for name, params in groups.items() if params])
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, 5760))
        initial_lrs = [g["lr"] for g in optimizer.param_groups]
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(args.cycles):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.accumulation):
                with torch.autocast(device.type, dtype=(torch.float16 if device.type == "cuda"
                                                        else torch.bfloat16)):
                    output = model(image)
                    loss = torch.nn.functional.l1_loss(output.float(), target.float())
                scaler.scale(loss / args.accumulation).backward()
            scaler.unscale_(optimizer)
            assert torch.isfinite(loss)
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            if arm != "control":
                for i in model.replaced_indices:
                    grad = model.refinement[i].ffn.project_out.weight.grad
                    assert grad is not None and grad.norm() > 0
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        item = dict(arm=arm, kind="synthetic_only", initialized_max_abs_error=difference,
                    initial_group_lrs=initial_lrs, final_group_lrs=[g["lr"] for g in optimizer.param_groups],
                    missing_tensors=len(report.missing_keys), replacement=model.replacement_profile(args.size, args.size),
                    total_parameters=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    seconds_per_optimizer_step=(time.perf_counter() - started) / args.cycles,
                    peak_allocated_mib=(torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None))
        results.append(item)
        print(json.dumps(item), flush=True)
        groups.clear()
        del model, optimizer, scaler, schedule, output, loss
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.output:
        atomic_json(args.output, dict(device=str(device), size=args.size, batch_size=args.batch_size,
                                     accumulation=args.accumulation, cycles=args.cycles, results=results))


if __name__ == "__main__":
    main()
