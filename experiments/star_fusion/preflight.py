"""Disposable synthetic GPU update at full replacement; never trains a run."""
import gc
import time
import torch
import torch.nn.functional as F
from evaluate_experiment import clean_state_dict
from utils.cart_backbone_scope import cart_backbone_trainable,is_cart_main_backbone_parameter
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR


def protocol(cfg):return {k:cfg[k] for k in ('source_sha256','official_sha256','precision','lr','backbone_lr','new_module_lr','replacement_updates')}


def run(jobs,path):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    if jobs[0]['precision']=='bf16-mixed' and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported')
    torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False
    digest=file_digest(jobs[0]['official'])
    if digest!=jobs[0]['official_sha256']:raise RuntimeError('Official checkpoint changed')
    weights=clean_state_dict(torch.load(jobs[0]['official'],map_location='cpu',weights_only=False,mmap=True))
    records=[]
    for cfg in jobs:
        torch.manual_seed(20261013)
        model=AdaIR(configuration='star_fusion_'+cfg['arm']);model.load_state_dict(weights,strict=False)
        for name,p in model.named_parameters():
            active=cart_backbone_trainable(name,'decoder_latent') or model.is_adapter_parameter(name) or model.is_frequency_parameter(name)
            p.requires_grad_(active and not model.is_permanently_frozen_parameter(name))
        model=model.cuda().train();groups={k:[] for k in ('frequency_shared','new_modules','main_backbone')}
        for name,p in model.named_parameters():
            if p.requires_grad:
                key='new_modules' if model.is_adapter_parameter(name) else 'main_backbone' if is_cart_main_backbone_parameter(name) else 'frequency_shared'
                groups[key].append(p)
        rates=dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
        optimizer=torch.optim.AdamW([dict(name=k,params=v,lr=rates[k]) for k,v in groups.items() if v],weight_decay=.01)
        image=torch.rand(2,3,192,192,device='cuda')
        amp=lambda:torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16-mixed')
        with torch.no_grad(),amp():
            model.set_replacement_progress(0.);original=model(image)
            model.set_replacement_progress(1.);replaced=model(image)
            startup_change=float((replaced.float()-original.float()).square().mean().sqrt())
        del original,replaced
        optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        start=time.perf_counter();losses=[]
        for _ in range(4):
            image=torch.rand(2,3,192,192,device='cuda');target=torch.rand_like(image)
            with amp():restored=model(image);loss=F.l1_loss(restored.float(),target.float())
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite synthetic loss')
            (loss/4).backward();losses.append(float(loss.detach()))
        for name,p in model.named_parameters():
            if model.is_adapter_parameter(name) and (p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum()==0):
                raise RuntimeError('Invalid new-interaction gradient: '+name)
        norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],float('inf'),error_if_nonfinite=True)
        new_gradients={name:float(p.grad.detach().float().norm()) for name,p in model.named_parameters() if model.is_adapter_parameter(name)}
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):raise RuntimeError('Nonfinite synthetic update')
        torch.cuda.synchronize()
        row=dict(arm=cfg['arm'],passed=True,losses=losses,gradient_norm=float(norm),new_gradient_norms=new_gradients,startup_output_change_rms=startup_change,
            new_parameters=sum(p.numel() for n,p in model.named_parameters() if model.is_adapter_parameter(n)),
            peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
            short_seconds_per_batch=(time.perf_counter()-start)/4,
            note='Synthetic full-replacement workload, not a performance or epoch-speed result; nothing saved as training weights.')
        records.append(row);print('GPU preflight:',row,flush=True)
        del optimizer,model,groups,image,target,restored,loss;gc.collect();torch.cuda.empty_cache()
    if file_digest(jobs[0]['official'])!=digest:raise RuntimeError('Original weights changed')
    atomic_json(path,dict(protocol=protocol(jobs[0]),passed=True,records=records,trained_weights_saved=False,official_unchanged=True))
