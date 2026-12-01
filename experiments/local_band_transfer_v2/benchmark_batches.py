"""Disposable GPU benchmarks; never save model weights or change training recipes.

Cases compare eight images per AdamW update:4+4,6+2(weighted),8. Each case has
a separate process/CUDA allocator and reloads the SAME real checkpoint/moments.
Optimizer steps affect only the throwaway in-memory model. This is a throughput
test, not a restoration-quality evaluation or a full DataLoader/Lightning epoch.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .continue_run import file_hash
from .run import ROOT, check_gpu_idle

PLANS = {"batch4": (4, 4), "batch6_plus2": (6, 2), "batch8": (8,)}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=ROOT / "ckpt/adair5d.ckpt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--case", choices=PLANS)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--updates", type=int, default=12)
    p.add_argument("--threads", type=int, default=2)
    return p


def sandbox(args):
    import torch
    import torch.nn.functional as F
    from train_experiment import load_model_weights
    from utils.model_factory import build_model
    from utils.cart_backbone_scope import cart_backbone_trainable, is_cart_main_backbone_parameter

    if args.warmup < 1 or args.updates < 1 or args.threads < 1:
        raise ValueError("Use positive benchmark budgets/CPU threads")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(20261201)
    saved = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp = saved["hyper_parameters"]
    variant = hp["model_variant"]
    if variant != "cart_ablation_fre_replace_v2_proposal" or hp["cart_backbone_scope"] != "decoder_latent":
        raise RuntimeError("This benchmark is scoped to the running Fre replacement/decoder_latent recipe")
    model = build_model(variant)
    model.load_state_dict({k.removeprefix("net."): v for k, v in saved["state_dict"].items()}, strict=True)
    model = model.cuda().train()
    buckets = dict(frequency_shared=[], new_modules=[], main_backbone=[])
    for name, parameter in model.named_parameters():
        trainable = (cart_backbone_trainable(name, "decoder_latent") or model.is_adapter_parameter(name)
                     or model.is_frequency_parameter(name)) and not model.is_permanently_frozen_parameter(name)
        parameter.requires_grad_(trainable)
        group = ("new_modules" if model.is_adapter_parameter(name) else
                 "main_backbone" if is_cart_main_backbone_parameter(name) else "frequency_shared")
        buckets[group].append(parameter)
    optimizer = torch.optim.AdamW([dict(params=values, name=name, lr=1e-6) for name, values in buckets.items()])
    if [g["name"] for g in saved["optimizer_states"][0]["param_groups"]] != list(buckets):
        raise RuntimeError("Optimizer group/order mismatch")
    optimizer.load_state_dict(saved["optimizer_states"][0])
    # Match actual training after its first validation: frozen reference stays
    # resident on GPU, even though training loss does not run its forward pass.
    reference = build_model("original")
    reference.load_state_dict(load_model_weights(args.reference), strict=True)
    reference = reference.eval().requires_grad_(False).cuda()
    epoch, step = saved["epoch"], saved["global_step"]
    del saved
    gc.collect()
    x = torch.rand(8, 3, 192, 192, device="cuda")
    target = torch.rand_like(x)
    plan = PLANS[args.case]
    assert sum(plan) == 8
    losses = []

    def update():
        optimizer.zero_grad(set_to_none=True)
        offset = 0
        for count in plan:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(x[offset:offset + count])
                # Correct weighting for uneven6+2 microbatches; not an ordinary
                # accumulate_grad_batches=2 mean-of-two-means.
                loss = F.l1_loss(prediction, target[offset:offset + count]) * (count / 8)
            loss.backward()
            losses.append(loss.detach())
            offset += count
        optimizer.step()

    for _ in range(args.warmup):
        update()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for _ in range(args.updates):
        update()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    finite_loss = all(bool(torch.isfinite(v)) for v in losses)
    finite_grad = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    if not finite_loss or not finite_grad:
        raise RuntimeError("Nonfinite benchmark loss/gradients")
    free, total = torch.cuda.mem_get_info()
    return dict(status="ok", case=args.case, microbatches=list(plan), effective_batch=8,
                source_epoch_index=epoch, source_global_step=step,
                measured_updates=args.updates, disposable_optimizer_updates=args.warmup + args.updates,
                elapsed_seconds=elapsed, seconds_per_update=elapsed / args.updates,
                images_per_second=8 * args.updates / elapsed,
                peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
                device_free_after_MiB=free / 2**20, device_total_MiB=total / 2**20,
                finite_loss=finite_loss, finite_gradients=finite_grad,
                full_epoch_estimate=False, formal_model_checkpoint_written=False)


def main():
    args = parser().parse_args()
    args.ckpt = args.ckpt.resolve(strict=True)
    args.reference = args.reference.resolve(strict=True)
    if args.case:
        try:
            result = sandbox(args)
        except Exception as exc:
            import torch
            if not isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            result = dict(status="out_of_memory", case=args.case, microbatches=list(PLANS[args.case]),
                          message=str(exc), formal_model_checkpoint_written=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        return
    check_gpu_idle()
    before = file_hash(args.ckpt)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for case in PLANS:
        check_gpu_idle()
        path = args.output / (case + ".json")
        cmd = [sys.executable, "-u", "-m", "experiments.local_band_transfer_v2.benchmark_batches",
               "--ckpt", str(args.ckpt), "--reference", str(args.reference), "--case", case,
               "--output", str(path), "--warmup", str(args.warmup), "--updates", str(args.updates),
               "--threads", str(args.threads)]
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        results.append(json.loads(path.read_text()))
    if file_hash(args.ckpt) != before:
        raise RuntimeError("Source checkpoint changed during the benchmark")
    summary = dict(checkpoint=str(args.ckpt), checkpoint_sha256=before, source_unchanged=True,
                   benchmark_code_sha256=file_hash(__file__), results=results,
                   caveat="GPU compute plus real AdamW state/steps on disposable copies, no formal training writes; excludes DataLoader/Lightning/validation/checkpoint I/O")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
