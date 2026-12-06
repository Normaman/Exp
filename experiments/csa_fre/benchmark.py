"""Idle-GPU disposable synthetic gradient/memory smoke, no weights written."""
import argparse
import json
import time
from pathlib import Path

import torch
from experiments.local_band_transfer_v2.run import check_gpu_idle
from experiments.lifting_recovery.run import default_source
from train_experiment import load_model_weights
from .model import AdaIR,optimizer_groups,initialization_record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-ckpt',type=Path)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--patch-size',type=int,default=192)
    args=p.parse_args()
    if min(args.batch_size,args.patch_size)<1 or args.patch_size%8:
        raise ValueError('Positive batch/patch divisible by8 required')
    check_gpu_idle()
    torch.set_num_threads(2);torch.manual_seed(20261013)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=AdaIR(source_state=load_model_weights(args.init_ckpt or default_source())).cuda().train()
    opt=torch.optim.AdamW(optimizer_groups(net,5e-6,1e-5,5e-5),weight_decay=.01)
    initial=initialization_record(net)
    image=torch.rand(args.batch_size,3,args.patch_size,args.patch_size,device='cuda');target=image*.9+.02
    torch.cuda.reset_peak_memory_stats();rows=[]
    for step in range(2):
        opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.monotonic()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prediction=net(image);loss=(prediction.float()-target).abs().mean()
        loss.backward()
        torch.cuda.synchronize();backward_seconds=time.monotonic()-start
        missing=[n for n,p in net.named_parameters() if p.requires_grad and p.grad is None]
        if missing or not all(torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad):
            raise RuntimeError('Missing/nonfinite active gradients: '+repr(missing))
        opt.step();torch.cuda.synchronize()
        rows.append(dict(step=step,forward_backward_seconds=backward_seconds,
                         loss=float(loss.detach())))
        del prediction,loss
    print(json.dumps(dict(kind='disposable synthetic check, NOT real training throughput/quality',
        formal_updates=0,synthetic_updates=2,weight_files_written=0,
        batch=args.batch_size,patch=args.patch_size,precision='bf16-mixed',
        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
        iterations=rows,initialization=initial)),flush=True)


if __name__=='__main__':
    main()
