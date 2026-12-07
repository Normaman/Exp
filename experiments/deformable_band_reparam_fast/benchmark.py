"""Short synthetic forward/backward timing, no optimizer steps or real training."""
import gc
import math
import time
import torch
from .runtime import install,restore_native

CANDIDATES=(
    dict(row_chunk=8,checkpoint_levels=[1,2,3]),
    dict(row_chunk=16,checkpoint_levels=[1,2,3]),
    dict(row_chunk=32,checkpoint_levels=[3]),
    dict(row_chunk=32,checkpoint_levels=[]),
    dict(row_chunk=0,checkpoint_levels=[]),
)


def gradients(net):
    return {n:p.grad.detach().float().cpu().clone() for n,p in net.named_parameters()
            if p.requires_grad and p.grad is not None}


def equivalence(net,settings,device):
    """FP32 whole-model output/ALL active gradients at trained weights."""
    restore_native(net);net.train();net.zero_grad(set_to_none=True)
    generator=torch.Generator(device=device).manual_seed(73513)
    x=torch.rand(1,3,32,40,device=device,generator=generator)
    y=torch.rand(x.shape,device=device,generator=generator)
    with torch.autocast(device_type=torch.device(device).type,enabled=False):
        reference=net(x);(reference-y).abs().mean().backward()
        reference=reference.detach().cpu();expected=gradients(net)
        net.zero_grad(set_to_none=True);install(net,settings)
        actual=net(x);(actual-y).abs().mean().backward()
        error=float((actual.detach().cpu()-reference).abs().max())
        obtained=gradients(net)
    if obtained.keys()!=expected.keys():
        raise RuntimeError('Runtime changed active gradient coverage')
    total,delta,maximum=0.,0.,0.
    for n in expected:
        a,b=obtained[n],expected[n]
        if not torch.isfinite(a).all():raise RuntimeError('Nonfinite optimized gradient: '+n)
        maximum=max(maximum,float((a-b).abs().max()))
        total+=float(b.double().square().sum());delta+=float((a.double()-b.double()).square().sum())
    relative=math.sqrt(delta/max(total,1e-24))
    report=dict(max_output_error=error,max_gradient_error=maximum,relative_gradient_l2=relative,
                output_atol=2e-6,gradient_atol=1e-5,gradient_relative_limit=1e-3)
    report['passed']=error<=2e-6 and maximum<=1e-5 and relative<=1e-3
    net.zero_grad(set_to_none=True)
    return report


def time_candidate(net,settings,image,target,cfg,warmup,repeats):
    if settings is None:restore_native(net)
    else:install(net,settings)
    net.train()
    for i in (1,2,3):getattr(net,f'fre{i}').frequency_refine.collect_diagnostics=False
    net.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
    amp=cfg['precision']=='bf16-mixed'
    def step():
        net.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):prediction=net(image)
        loss=(prediction.float()-target.float()).abs().mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite benchmark loss')
        loss.backward()
    for _ in range(warmup):step()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for _ in range(repeats):step()
    torch.cuda.synchronize()
    result=dict(settings=settings,seconds_per_batch=(time.perf_counter()-start)/repeats,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved())
    net.zero_grad(set_to_none=True)
    return result


def choose_fastest(net,cfg,warmup=2,repeats=3):
    if not torch.cuda.is_available():raise RuntimeError('Idle CUDA GPU required for timing')
    if warmup<1 or repeats<2:raise ValueError('Need warmup>=1 and repeats>=2')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    device=torch.device('cuda');net.to(device)
    generator=torch.Generator(device=device).manual_seed(94321)
    image=torch.rand(cfg['batch_size'],3,cfg['patch_size'],cfg['patch_size'],device=device,generator=generator)
    target=torch.rand(image.shape,device=device,generator=generator)
    # Represent the two FP32 AdamW moments absent in a no-optimizer benchmark.
    moment_bytes=sum(p.numel()*8 for p in net.parameters() if p.requires_grad)
    reserve=torch.empty(moment_bytes,dtype=torch.uint8,device=device)
    total=torch.cuda.get_device_properties(device).total_memory
    safety=2*1024**3
    baseline=time_candidate(net,None,image,target,cfg,warmup,repeats)
    print('BASELINE TIMING '+str(baseline),flush=True)
    rows=[]
    for settings in CANDIDATES:
        try:
            check=equivalence(net,settings,device)
            if not check['passed']:
                rows.append(dict(settings=settings,status='equivalence_failed',equivalence=check));continue
            row=time_candidate(net,settings,image,target,cfg,warmup,repeats)
            row.update(equivalence=check,status='passed' if row['peak_reserved_bytes']+safety<total else 'insufficient_memory_margin')
        except torch.cuda.OutOfMemoryError:
            net.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
            row=dict(settings=settings,status='oom')
        rows.append(row);print('CANDIDATE TIMING '+str(row),flush=True)
    eligible=[r for r in rows if r['status']=='passed' and r['seconds_per_batch']<baseline['seconds_per_batch']]
    if eligible:
        best=min(eligible,key=lambda r:r['seconds_per_batch']);settings=best['settings'];seconds=best['seconds_per_batch']
    else:
        settings=None;seconds=baseline['seconds_per_batch']
    restore_native(net);net.zero_grad(set_to_none=True)
    del image,target,reserve;net.cpu();gc.collect();torch.cuda.empty_cache()
    return dict(version=1,kind='synthetic compute timing; NO optimizer updates or real-data training',
        device=torch.cuda.get_device_name(device),torch_version=str(torch.__version__),
        cfg_batch=cfg['batch_size'],cfg_patch=cfg['patch_size'],precision=cfg['precision'],
        warmup=warmup,repeats=repeats,baseline=baseline,candidates=rows,selected=settings,
        estimated_compute_speedup=baseline['seconds_per_batch']/seconds,
        memory_margin_bytes=safety,optimizer_moment_reserve_bytes=moment_bytes,
        warning='Not end-to-end epoch throughput; dataloading/validation/logging not timed. No speedup selected if none measured.')
