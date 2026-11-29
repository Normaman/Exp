"""Synthetic preflight: no dataset, optimizer, fitting or checkpoint writes.

Checks exact initialized predictions, then a deliberately nonzero gate for
gradient propagation. Timing covers forward/backward only, not data loading,
validation or Adam states; it is not an epoch-time forecast.
"""

import argparse
import gc
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from net.model_frequency_expert_ablation import AdaIR as Original
from train_experiment import load_model_weights
from utils.cart_backbone_scope import cart_backbone_trainable
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR, ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt/adair5d.ckpt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--loss-scale", type=float, default=1.)
    parser.add_argument("--precision", choices=("16-mixed", "bf16-mixed"), default="bf16-mixed")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.size < 16 or args.size % 8 or min(args.batch_size, args.cycles, args.loss_scale) < 1:
        raise ValueError("Use positive batch/cycles and size >=16 divisible by8")
    if args.output and args.output.exists():
        raise FileExistsError("Choose a new diagnostic output; existing results are preserved")
    if args.device == "cuda":
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this process")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    state = load_model_weights(args.ckpt)
    torch.manual_seed(20261013)
    image = torch.rand(args.batch_size, 3, args.size, args.size, device=device)
    target = torch.rand_like(image)
    reference = Original(configuration="original").to(device).eval().requires_grad_(False)
    reference.load_state_dict(state, strict=True)
    with torch.inference_mode():
        expected = reference(image).clone()
    del reference
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    results = []
    for arm in args.arms:
        torch.manual_seed(20261013)
        model = AdaIR(configuration=f"context_spatial_{arm}").to(device).eval()
        model.load_state_dict(state, strict=False)
        with torch.inference_mode():
            output = model(image)
            difference = float((output - expected).abs().max())
            torch.testing.assert_close(output, expected, rtol=0, atol=1e-6)
        del output
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(cart_backbone_trainable(name, "decoder_latent") or
                model.is_frequency_parameter(name) or model.is_adapter_parameter(name))
        if arm != "control":
            with torch.no_grad():
                model.decoder_level1[2].attn.gamma.fill_(.1)
        model.train()
        def step():
            model.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=(torch.float16 if args.precision == "16-mixed"
                                                   else torch.bfloat16)):
                prediction = model(image)
                loss = F.l1_loss(prediction.float(), target.float())
            # Explicit scaling is available only for numerical diagnostics.
            # Default BF16 uses scale1; the offline study also defaults to BF16.
            (loss * args.loss_scale).backward()
            assert torch.isfinite(loss)
            for name, p in model.named_parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise AssertionError(f"Nonfinite gradient: {name}")
            if arm in {"local", "context"}:
                grad = model.decoder_level1[2].attn.condition_qk.weight.grad
                assert grad is not None and grad.norm() > 0, "Condition path is not learning"
        step()  # warm-up, synthetic only
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(args.cycles):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        record = dict(arm=arm, initialization_max_abs_error=difference,
            parameters=sum(p.numel() for p in model.parameters()),
            new_parameters=sum(p.numel() for n, p in model.named_parameters() if model.is_adapter_parameter(n)),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            synthetic_forward_backward_seconds=(time.perf_counter() - started) / args.cycles,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
            nonzero_condition_gradients=arm in {"local", "context"},
            diagnostic_gate=.1 if arm != "control" else None)
        record["diagnostic_loss_scale"] = args.loss_scale
        record["precision"] = args.precision
        results.append(record)
        print(json.dumps(record), flush=True)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.output:
        atomic_json(args.output, dict(no_training=True, no_optimizer=True,
            checkpoint_sha256=file_digest(args.ckpt), device=args.device, size=args.size,
            batch_size=args.batch_size, cycles=args.cycles, results=results))


if __name__ == "__main__":
    main()
