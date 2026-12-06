"""Idle-GPU synthetic memory check. Disposable model only; no real data or weight files written."""
import argparse
import json
import time
from pathlib import Path

import torch

from experiments.lifting_recovery.run import default_source
from experiments.local_band_transfer_v2.run import check_gpu_idle
from train_experiment import load_model_weights
from .model import AdaIR,optimizer_groups
from .losses import reconstruction_terms,GradientBudget


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-ckpt",type=Path)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--patch-size",type=int,default=192)
    args = p.parse_args()
    if min(args.batch_size,args.patch_size) < 1 or args.patch_size % 8:
        raise ValueError("Positive counts and patch divisible by8 required")
    check_gpu_idle()
    if not torch.cuda.is_available():
        raise RuntimeError("Synthetic peak-memory check requires idle CUDA GPU")
    torch.set_num_threads(2)
    torch.manual_seed(20261013)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = AdaIR(source_state=load_model_weights(args.init_ckpt or default_source())).cuda().train()
    optimizer = torch.optim.AdamW(optimizer_groups(net,5e-6,1e-5,5e-5),betas=(.9,.999),eps=1e-8,weight_decay=.01)
    image = torch.rand(args.batch_size,3,args.patch_size,args.patch_size,device="cuda")
    target = (image*.9+.02).clamp(0,1)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            prediction,auxiliary = net(image,return_aux=True)
            terms = reconstruction_terms(prediction,target,auxiliary,dict(background=.01,residual=.01,closure=.005))
            # Probe BOTH iterations: measure memory after heads/Adam states open,
            # not just the cheaper first zero-readout backward.
            budget = GradientBudget(.2,1)
            probe = budget.calibrate(terms["main"],terms["auxiliary"],net.gradient_probe_parameters(),step)
            loss = terms["main"]+budget.scale*terms["auxiliary"]
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()):
            raise RuntimeError("Missing/nonfinite synthetic gradient")
        optimizer.step()  # In-memory disposable synthetic model ONLY.
        torch.cuda.synchronize()
        rows.append(dict(iteration=step,seconds=time.monotonic()-started,loss=float(loss.detach()),probe=probe))
        del prediction,auxiliary,terms,loss
    print(json.dumps(dict(kind="synthetic memory smoke; NOT formal training or quality evidence",
        batch=args.batch_size,patch=args.patch_size,precision="bf16-mixed",formal_updates=0,
        disposable_synthetic_updates=2,weight_files_written=0,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
        gpu_total_mib=torch.cuda.get_device_properties(0).total_memory/1024**2,iterations=rows)),flush=True)


if __name__ == "__main__":
    main()
