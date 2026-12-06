"""Synthetic memory/gradient screen; no optimizer steps or checkpoint writes."""
import argparse
import json
import statistics
import time
from pathlib import Path
import torch
from train_experiment import load_model_weights
from utils.evaluation_progress import atomic_json
from experiments.local_band_transfer_v2.run import check_gpu_idle
from .model import AdaIR,optimizer_groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-ckpt",type=Path,required=True)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--patch-size",type=int,default=192)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    check_gpu_idle()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261013)
    net = AdaIR(source_state=load_model_weights(args.init_ckpt)).cuda().train()
    groups = optimizer_groups(net,5e-6,1e-5,5e-5)
    versions = [p._version for p in net.parameters()]
    adam = [torch.zeros_like(p) for group in groups for p in group["params"] for _ in range(2)]
    image = torch.rand(args.batch_size,3,args.patch_size,args.patch_size,device="cuda")
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for index in range(args.repeats+1):
        net.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); start = time.monotonic()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred = net(image)
            loss = (pred.float()-image*.8).abs().mean()
        loss.backward()
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        if index:
            durations.append(elapsed)
        print(f"PROBE {index}: {elapsed:.3f}s",flush=True)
        del pred,loss
    gradients = {}
    for name,p in net.named_parameters():
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
            raise RuntimeError("Invalid gradient: "+name)
        if name.endswith(("core.kernel_head.weight","core.gain_head.weight","core.fuse.weight")):
            gradients[name] = float(p.grad.float().norm())
            if gradients[name] <= 0:
                raise RuntimeError("Dead new path: "+name)
    if versions != [p._version for p in net.parameters()]:
        raise RuntimeError("Probe modified weights")
    report = dict(status="passed",optimizer_updates=0,parameters_unchanged=True,
        device=torch.cuda.get_device_name(),batch=args.batch_size,patch=args.patch_size,
        median_forward_backward_seconds=statistics.median(durations),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        persistent_adam_bytes=sum(p.numel()*p.element_size() for p in adam),
        gradients=gradients,caveat="Synthetic compute probe incl. persistent Adam buffers, not full epoch or optimizer-step peak")
    print(json.dumps(report,indent=2),flush=True)
    if args.output:
        atomic_json(args.output,report)


if __name__ == "__main__":
    main()
