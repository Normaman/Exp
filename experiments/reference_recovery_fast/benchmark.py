"""Compare frozen-start execution using cloned optimizer states, four microbatches.

Virtual updates are verification only: no trained checkpoints are saved and
the source checkpoint is never modified. Inputs come from the next training
epoch's deterministic sampler, not the benchmark test sets.
"""
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from lightning.pytorch.plugins.precision import MixedPrecision

from experiments.reference_recovery.train import ReferenceExperiment
from experiments.reference_recovery.model import TARGET
from experiments.reference_recovery.runtime import ROOT
from experiments.official_msfn.data import EpochDataset
from experiments.official_msfn.run import ensure_gpu_idle
from train_experiment import build_parser
from utils.evaluation_progress import atomic_json,file_digest
from .construct import from_checkpoint
from .engine import FastReferenceExperiment
from .execution import fast_execution
from .runtime import execution_digest

SOURCE=ROOT/'experiment_checkpoints/reference-recovery-v2-contribution-40-seed20261013/last.ckpt'


def sample_batches(payload,count=4):
    opts=build_parser().parse_args([])
    opts.seed=20261013;opts.validation_fraction=.1;opts.patch_size=192
    opts.samples_per_epoch=3072;opts.sampling_strategy='original_profile';opts.dataset_split='train'
    opts.initial_sampler_epoch=payload['epoch']+1
    dataset=EpochDataset(opts)
    keys=list(dataset._sampler)[:count*2]
    batches=[]
    for offset in range(0,len(keys),2):
        records=[dataset[key] for key in keys[offset:offset+2]]
        batches.append(((['check-a','check-b'],torch.tensor([int(r[0][1]) for r in records])),
                        torch.stack([r[1] for r in records]),torch.stack([r[2] for r in records])))
    return batches


def execute(payload,batches,fast):
    torch.manual_seed(20261013)
    kind=FastReferenceExperiment if fast else ReferenceExperiment
    model,opt,scheduler=from_checkpoint(payload,kind,'cuda')
    plugin=MixedPrecision('bf16-mixed','cuda')
    if fast:model._trainer=SimpleNamespace(accumulate_grad_batches=4,num_devices=1,precision_plugin=plugin)
    collected=[]
    model.log=lambda *a,**kw:None
    model.log_dict=lambda values,**kw:collected.append({k:v.detach() if isinstance(v,torch.Tensor) else v for k,v in values.items()})
    images=[(meta,x.cuda(),y.cuda()) for meta,x,y in batches]
    def microbatch(batch):
        with plugin.forward_context():loss=model.training_step(batch,0)
        if fast:model.on_before_backward(loss/4)
        (loss/4).backward()
        if fast:model.on_after_backward()
    cache_context=fast_execution() if fast else nullcontext(None)
    with cache_context as cache:
        # Warm kernels and index cache without taking an optimizer step.
        opt.zero_grad(set_to_none=True);microbatch(images[0]);opt.zero_grad(set_to_none=True)
        collected.clear();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for batch in images:microbatch(batch)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()/2**20
        reserved=torch.cuda.max_memory_reserved()/2**20
        gradients={n:p.grad.detach().cpu().clone() for n,p in model.net.named_parameters() if p.grad is not None}
        opt.step();scheduler.step();torch.cuda.synchronize()
        weights={n:p.detach().cpu().clone() for n,p in model.net.named_parameters()}
        moments={idx:{k:v.detach().cpu().clone() if isinstance(v,torch.Tensor) else v for k,v in state.items()}
                 for idx,state in opt.state_dict()['state'].items()}
        diagnostics=[{k:float(v) if isinstance(v,torch.Tensor) else v for k,v in r.items()} for r in collected]
        summary=dict(seconds_four_microbatches=elapsed,seconds_per_batch=elapsed/4,peak_allocated_mib=peak,
            peak_reserved_mib=reserved,
            optimizer_successful_steps=model._optimizer_successful_steps,
            scheduler_last_epoch=scheduler.last_epoch,
            diagnostics=diagnostics,cache_hits=cache.hits if cache else 0,
            cache_misses=cache.misses if cache else 0,cache_mib=cache.bytes/2**20 if cache else 0)
    del model,opt,scheduler,images;gc.collect();torch.cuda.empty_cache()
    return summary,gradients,weights,moments


def relative_error(left,right):
    square=sum(float(v.double().square().sum()) for v in left.values())
    error=sum(float((left[k].double()-right[k].double()).square().sum()) for k in left)
    return (error/max(square,1e-300))**.5


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--output',type=Path,default=ROOT/'experiment_results/reference_recovery_fast/preflight/benchmark.json')
    args=p.parse_args();ensure_gpu_idle();torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False
    digest=file_digest(args.source);execution_sha=execution_digest()
    payload=torch.load(args.source,map_location='cpu',weights_only=False,mmap=True)
    batches=sample_batches(payload)
    results=[]
    for fast in (False,True):
        print('Checking fast execution' if fast else 'Checking original execution',flush=True)
        results.append(execute(payload,batches,fast))
    old,fast=results
    grad_error=relative_error(old[1],fast[1])
    route_old={k:v for k,v in old[1].items() if k.startswith(TARGET)}
    route_new={k:fast[1][k] for k in route_old}
    initial={k.removeprefix('net.'):v for k,v in payload['state_dict'].items() if k.startswith('net.')}
    updates={k:old[2][k]-initial[k] for k in old[2]}
    fast_updates={k:fast[2][k]-initial[k] for k in fast[2]}
    update_error=relative_error(updates,fast_updates)
    max_weight_error=max(float((old[2][k]-fast[2][k]).abs().max()) for k in old[2])
    moment_error=max(relative_error({str(k):v[field] for k,v in old[3].items() if field in v},
                                     {str(k):v[field] for k,v in fast[3].items() if field in v})
                     for field in ('exp_avg','exp_avg_sq'))
    passed=(grad_error<.005 and relative_error(route_old,route_new)<.005
            and update_error<.005 and max_weight_error<1e-6 and digest==file_digest(args.source))
    passed=passed and execution_sha==execution_digest()
    report=dict(source=str(args.source.resolve()),source_sha256=digest,source_epoch=payload['epoch']+1,
        original=old[0],fast=fast[0],speedup=old[0]['seconds_per_batch']/fast[0]['seconds_per_batch'],
        execution_sha256=execution_sha,
        gradient_relative_l2_error=grad_error,attention_gradient_relative_l2_error=relative_error(route_old,route_new),
        parameter_update_relative_l2_error=update_error,parameter_max_abs_difference=max_weight_error,
        optimizer_moment_max_relative_l2_error=moment_error,source_checkpoint_unchanged=digest==file_digest(args.source),
        accumulation=4,batch_size=2,patch_size=192,precision='bf16-mixed',passed=passed,
        note='Four real training microbatches; cloned virtual optimizer updates only, no trained weight saved. '
             'GPU floating-point results are compared within stated tolerances, not bitwise identity.',
        thresholds=dict(gradient_relative_l2=.005,attention_gradient_relative_l2=.005,
                        parameter_update_relative_l2=.005,parameter_max_abs=1e-6))
    atomic_json(args.output,report);print(json.dumps(report,indent=2))
    if not passed:raise RuntimeError('Fast execution equivalence checks failed')


if __name__=='__main__':main()
