"""Idle-GPU comparison; synthetic forwards/backwards, NO optimizer updates.

Run after the old trainer exits, never concurrently. Times exclude data loading,
optimizer.step, logs and validation, so cannot promise the same epoch speedup.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import torch

from train_experiment import load_model_weights
from utils.evaluation_progress import atomic_json
from experiments.local_band_transfer_v2.run import check_gpu_idle
from .fast_runtime import install
from .model import AdaIR


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--init-ckpt", type=Path, default=Path("ckpt/adair5d.ckpt"))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--patch-size", type=int, default=192)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if min(args.batch_size, args.repeats, args.rounds) < 1 or args.patch_size < 8 or args.patch_size % 8:
        raise ValueError("Invalid probe dimensions")
    cuda = args.device == "cuda"
    if cuda:
        check_gpu_idle()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requires a free BF16 CUDA device")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    original = load_model_weights(args.init_ckpt)
    torch.manual_seed(20261203)
    image = torch.rand(args.batch_size, 3, args.patch_size, args.patch_size, device=args.device)
    target = image * .8
    reference_output = reference_gradients = None
    report = dict(optimizer_updates=0, batch_size=args.batch_size, patch_size=args.patch_size,
        precision="bf16-mixed" if cuda else "FP32", rounds=[],
        caveat="Synthetic forward/backward + persistent Adam buffers only; not epoch/optimizer-step throughput")
    for round_index in range(args.rounds):
        # Reverse the second round to reduce simple warmup/order bias.
        order = ("native", "lean", "grouped") if round_index % 2 == 0 else ("grouped", "lean", "native")
        for backend in order:
            torch.manual_seed(20261203)
            net = AdaIR().to(args.device).train()
            net.load_state_dict(original, strict=False)
            if backend != "native":
                install(net, backend)
            versions = [v._version for v in net.parameters()]
            buffers = [torch.zeros_like(v) for v in net.parameters() for _ in range(2)]
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            durations = []
            for step in range(args.repeats + 2):
                net.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.synchronize()
                started = time.monotonic()
                with torch.autocast(args.device, dtype=torch.bfloat16, enabled=cuda):
                    output = net(image)
                    loss = (output.float() - target).abs().mean()
                loss.backward()
                if cuda:
                    torch.cuda.synchronize()
                if step >= 2:
                    durations.append(time.monotonic() - started)
            if versions != [v._version for v in net.parameters()]:
                raise RuntimeError("Probe mutated a model parameter")
            gradients = {}
            for name, parameter in net.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise RuntimeError("Missing/nonfinite gradient: " + name)
                gradients[name] = parameter.grad.detach().float().cpu()
            output_cpu = output.detach().float().cpu()
            if reference_output is None:
                reference_output, reference_gradients = output_cpu, gradients
            gradient_diff = sum(float((g - reference_gradients[n]).double().square().sum())
                                for n, g in gradients.items())
            gradient_energy = sum(float(g.double().square().sum()) for g in reference_gradients.values())
            relative_gradient_error = (gradient_diff / max(gradient_energy, 1e-30)) ** .5
            output_error = float((output_cpu - reference_output).abs().max())
            if backend == "lean":
                torch.testing.assert_close(output_cpu, reference_output, rtol=0, atol=0)
                if gradient_diff != 0:
                    raise RuntimeError("Lean training gradient differs from native")
            elif backend == "grouped":
                torch.testing.assert_close(output_cpu, reference_output, rtol=.025, atol=2e-4)
                if relative_gradient_error > .03:
                    raise RuntimeError("Grouped gradients failed the BF16 equivalence screen")
            row = dict(round=round_index + 1, backend=backend, seconds=durations,
                median_seconds=statistics.median(durations), output_max_error=output_error,
                relative_gradient_l2_error=relative_gradient_error, parameters_unchanged=True,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30 if cuda else None)
            report["rounds"].append(row)
            print(json.dumps(row), flush=True)
            del net, buffers, output, loss, parameter, gradients, output_cpu
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
    medians = {backend: statistics.median([t for r in report["rounds"] if r["backend"] == backend
                                          for t in r["seconds"]]) for backend in ("native", "lean", "grouped")}
    report.update(status="passed", median_seconds=medians,
        synthetic_speedup={k: medians["native"] / v for k, v in medians.items()})
    print(json.dumps(report, indent=2), flush=True)
    if args.output:
        atomic_json(args.output, report)


if __name__ == "__main__":
    main()
