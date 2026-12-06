"""Short CUDA memory/compute screen, no optimizer updates or saved weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from train_experiment import load_model_weights
from utils.evaluation_progress import atomic_json
from experiments.local_band_transfer_v2.run import check_gpu_idle
from .model import AdaIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-ckpt", type=Path, default=Path("ckpt/adair5d.ckpt"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.patch_size < 8 or args.patch_size % 8 or args.repeats < 1:
        raise ValueError("Invalid probe dimensions")
    check_gpu_idle()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A free BF16 CUDA device is required")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(20261203)
    net = AdaIR().cuda().train()
    net.load_state_dict(load_model_weights(args.init_ckpt), strict=False)
    versions = [p._version for p in net.parameters()]
    # Reserve the persistent FP32 exp_avg/exp_avg_sq that AdamW will allocate.
    # This is not an optimizer step, nor an exact measurement of step temporaries.
    adam_buffers = [torch.zeros_like(p) for p in net.parameters() for _ in range(2)]
    image = torch.rand(args.batch_size, 3, args.patch_size, args.patch_size, device="cuda")
    target = image * .8
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for index in range(args.repeats + 1):
        net.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = net(image)
            loss = (prediction.float() - target).abs().mean()
        loss.backward()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite CUDA probe")
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        if index:
            durations.append(elapsed)
        print(f"Probe {index}/{args.repeats}: {elapsed:.3f}s; L1={float(loss.detach()):.6f}", flush=True)
        del prediction, loss
    gradients = {}
    for name, parameter in net.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError("Missing/nonfinite CUDA gradient: " + name)
        if name.endswith(("afrm.mix.weight", "scb.qkv.weight", "scb.outputs.0.weight")):
            norm = float(parameter.grad.float().norm())
            if norm <= 0:
                raise RuntimeError("Dead CUDA recovery path: " + name)
            gradients[name] = norm
    if versions != [p._version for p in net.parameters()]:
        raise RuntimeError("Probe unexpectedly mutated a model parameter")
    free, total = torch.cuda.mem_get_info()
    report = dict(status="passed", optimizer_updates=0, parameters_unchanged=True,
        device=torch.cuda.get_device_name(), batch_size=args.batch_size, patch_size=args.patch_size,
        new_module_gradient_norms=gradients,
        trainable_parameters=sum(p.numel() for p in net.parameters()),
        adam_persistent_buffers_bytes=sum(p.numel() * p.element_size() for p in adam_buffers),
        median_forward_backward_seconds=statistics.median(durations),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        remaining_device_memory_gib=free / 2**30, total_device_memory_gib=total / 2**30,
        caveat="Synthetic CUDA compute/memory screen incl. persistent Adam buffers, NOT full epoch throughput or optimizer-step peak")
    print(json.dumps(report, indent=2), flush=True)
    if args.output is not None:
        atomic_json(args.output, report)


if __name__ == "__main__":
    main()
