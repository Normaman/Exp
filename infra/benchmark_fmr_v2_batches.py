"""Disposable CUDA throughput check; never writes model weights or training recipes."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from experiments.fmr_fre_v2.model import AdaIR, optimizer_groups
from experiments.fmr_fre_v2.losses import GradientBudget, reconstruction_terms
from experiments.lifting_recovery.run import default_source
from experiments.local_band_transfer_v2.run import check_gpu_idle
from train_experiment import load_model_weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-size', type=int, required=True)
    p.add_argument('--patch-size', type=int, default=192)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--iterations', type=int, default=8)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if min(args.batch_size, args.patch_size, args.warmup, args.iterations) < 1:
        raise ValueError('Positive settings required')
    check_gpu_idle()
    torch.set_num_threads(2)
    torch.manual_seed(20261013)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = AdaIR(source_state=load_model_weights(default_source())).cuda().train()
    opt = torch.optim.AdamW(optimizer_groups(net, 5e-6, 1e-5, 5e-5),
                            betas=(.9, .999), eps=1e-8, weight_decay=.01)
    image = torch.rand(args.batch_size, 3, args.patch_size, args.patch_size, device='cuda')
    target = image * .9 + .02
    budget = GradientBudget(.2, 25)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    # Last iteration separately measures a gradient-probe update, normally once/25 updates.
    for step in range(args.warmup + args.iterations + 1):
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        probe_step = step == 0 or step == args.warmup + args.iterations
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred, aux = net(image, return_aux=True)
            terms = reconstruction_terms(pred, target, aux,
                                         dict(background=.01, residual=.01, closure=.005))
            if probe_step:
                budget.calibrate(terms['main'], terms['auxiliary'],
                                 net.gradient_probe_parameters(), 0 if step == 0 else 25)
            loss = terms['main'] + budget.scale * terms['auxiliary']
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        rows.append(dict(step=step, seconds=elapsed, probe=probe_step))
        print(json.dumps(dict(batch=args.batch_size, **rows[-1])), flush=True)
        del pred, aux, terms, loss
    finite = all(p.grad is not None and torch.isfinite(p.grad).all().item()
                 for p in net.parameters())
    if not finite:
        raise RuntimeError('Missing/nonfinite gradients')
    times = [r['seconds'] for r in rows[args.warmup:-1]]
    avg = statistics.mean(times)
    probe_time = rows[-1]['seconds']
    report = dict(kind='synthetic disposable training throughput; no data loading/validation',
                  batch=args.batch_size, patch=args.patch_size, precision='bf16-mixed',
                  warmup=args.warmup, timed_updates=args.iterations,
                  mean_step_seconds=avg, median_step_seconds=statistics.median(times),
                  images_per_second=args.batch_size / avg,
                  probe_step_seconds=probe_time,
                  amortized_images_per_second=args.batch_size / ((24 * avg + probe_time) / 25),
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2,
                  formal_updates=0, weight_files_written=0, all_gradients_finite=finite,
                  iterations=rows)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print('RESULT ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
