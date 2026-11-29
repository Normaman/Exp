"""Synthetic forward/backward and initialization check; never trains on data."""

import argparse
import gc
import statistics
import time
from pathlib import Path

import torch

from experiments.restoration_state.model import AdaIR as RGBModel
from experiments.restoration_state.objective import objective, stage_metrics
from train_experiment import load_model_weights, batch_ssim
from utils.cart_backbone_scope import cart_backbone_trainable, is_cart_main_backbone_parameter
from utils.evaluation_progress import atomic_json
from .model import AdaIR, ARMS, LOCAL_PREFIX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--validation-batch-size", type=int, default=1)
    parser.add_argument("--warmup-cycles", type=int, default=1)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if (min(args.batch_size, args.accumulation, args.validation_batch_size, args.cycles) < 1
            or args.warmup_cycles < 0 or args.size % 8):
        raise ValueError("Use positive batches/cycles, nonnegative warmup and a size divisible by eight")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    state = load_model_weights(args.ckpt)
    torch.manual_seed(35)
    count = max(args.batch_size * args.accumulation, args.validation_batch_size)
    images = torch.rand(count, 3, args.size, args.size, device=device)
    targets = torch.rand_like(images)
    reference = RGBModel(configuration="state_rgb").to(device).eval()
    reference.load_state_dict(state, strict=True)
    with torch.inference_mode():
        expected = reference(images[:args.batch_size]).clone()
    gc.collect()
    results = []
    for arm in args.arms:
        torch.manual_seed(20261013)
        model = AdaIR(configuration=f"rgb_kba_{arm}").to(device).eval()
        report = model.load_state_dict(state, strict=False)
        with torch.inference_mode():
            actual = model(images[:args.batch_size])
            difference = float((actual - expected).abs().max())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        del actual
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(
                cart_backbone_trainable(name, "decoder_latent") or
                model.is_adapter_parameter(name) or model.is_frequency_parameter(name) or
                name.startswith(("state_proposals.", "state_updates.", "state_feedback.", "state_carry")))
            if model.is_permanently_frozen_parameter(name):
                parameter.requires_grad_(False)
        model.train()
        groups = {"new": [], "backbone": [], "shared": []}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                group = ("new" if model.is_adapter_parameter(name) else
                         "backbone" if is_cart_main_backbone_parameter(name) else "shared")
                groups[group].append(parameter)
        optimizer = torch.optim.AdamW([
            {"params": parameters, "lr": {"new": 1e-4, "backbone": 2e-6, "shared": 5e-6}[name]}
            for name, parameters in groups.items()])
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        # Keep the frozen RGB teacher resident, as in actual post-validation
        # training. Warm up before timing complete accumulated optimizer cycles.
        gradients = []
        timings = []
        for cycle in range(args.warmup_cycles + args.cycles):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            for micro in range(args.accumulation):
                left = micro * args.batch_size
                image = images[left:left + args.batch_size]
                target = targets[left:left + args.batch_size]
                with torch.autocast(device.type, dtype=torch.float16 if device.type == "cuda"
                                    else torch.bfloat16):
                    output, stages = model.forward_with_stages(image)
                    loss, _ = objective(output, stages, target, "rgb")
                scaler.scale(loss / args.accumulation).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if cycle >= args.warmup_cycles:
                timings.append(elapsed)
            # Host synchronizations for correctness checks are outside timing.
            assert torch.isfinite(loss)
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            if arm != "control":
                gradients.append(float(model.fre3.frequency_refine.local_update.output.weight.grad.norm()))
            if arm in {"cross", "high"} and cycle > 0:
                assert model.fre3.frequency_refine.local_update.condition[0].weight.grad.norm() > 0
        train_peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
        optimizer.zero_grad(set_to_none=True)
        del output, stages, loss
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        model.eval()
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16 if device.type == "cuda"
                                            else torch.bfloat16):
            image = images[:args.validation_batch_size]
            target = targets[:args.validation_batch_size]
            fixed = reference(image)
            output, stages = model.forward_with_stages(image)
            values = stage_metrics(stages, target)
            batch_ssim(output.clamp(0, 1), target)
            batch_ssim(fixed.clamp(0, 1), target)
            assert torch.isfinite(output).all()
        if device.type == "cuda":
            torch.cuda.synchronize()
        result = dict(arm=arm, initialized_max_abs_error=difference, missing_tensors=len(report.missing_keys),
                      total_parameters=sum(p.numel() for p in model.parameters()),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      added_parameters=sum(p.numel() for name, p in model.named_parameters()
                                           if name.startswith(LOCAL_PREFIX)),
                      batch_size=args.batch_size, accumulation=args.accumulation,
                      effective_batch=args.batch_size * args.accumulation,
                      median_optimizer_cycle_seconds=statistics.median(timings),
                      samples_per_second=args.batch_size * args.accumulation / statistics.median(timings),
                      peak_allocated_mib=train_peak,
                      validation_peak_allocated_mib=(torch.cuda.max_memory_allocated() / 2**20
                                                      if device.type == "cuda" else None),
                      output_gradient_norms=gradients)
        print(result, flush=True)
        results.append(result)
        groups.clear()
        del model, optimizer, output, stages, fixed, values
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.output:
        atomic_json(args.output, dict(kind="synthetic_only", size=args.size, device=str(device), results=results))


if __name__ == "__main__":
    main()
