"""Synthetic four-microbatch GPU check; never saves trained weights."""
import gc
import time

import torch
import torch.nn.functional as F

from evaluate_experiment import clean_state_dict
from utils.cart_backbone_scope import cart_backbone_trainable, is_cart_main_backbone_parameter
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR, TARGET


def protocol(cfg):
    return {key: cfg[key] for key in
            ('source_sha256', 'official_sha256', 'precision', 'mix_strength', 'mix_updates',
             'lr', 'backbone_lr', 'new_module_lr')}


def run(jobs, path):
    if not torch.cuda.is_available():
        raise RuntimeError('GPU preflight requires CUDA')
    if any(cfg['precision'] == 'bf16-mixed' for cfg in jobs) and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 is unsupported; use --precision 32-true for the entire study')
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    original_sha = file_digest(jobs[0]['official'])
    if original_sha != jobs[0]['official_sha256']:
        raise RuntimeError('Official weights changed')
    payload = torch.load(jobs[0]['official'], map_location='cpu', weights_only=False, mmap=True)
    official = clean_state_dict(payload)
    records = []
    for cfg in jobs:
        print(f'Synthetic preflight: {cfg["arm"]}; 4x batch2 crop192; no saved weights.', flush=True)
        torch.manual_seed(20261013)
        model = AdaIR(configuration='value_source_'+cfg['arm'])
        model.load_state_dict(official, strict=False)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(cart_backbone_trainable(name, 'decoder_latent')
                                     or model.is_adapter_parameter(name) or model.is_frequency_parameter(name))
        model.set_reference_progress(1., cfg['mix_strength'])
        model = model.cuda().train()
        groups = {name: [] for name in ('frequency_shared', 'new_modules', 'main_backbone')}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                key = ('new_modules' if model.is_adapter_parameter(name) else
                       'main_backbone' if is_cart_main_backbone_parameter(name) else 'frequency_shared')
                groups[key].append(parameter)
        rates = dict(frequency_shared=cfg['lr'], new_modules=cfg['new_module_lr'], main_backbone=cfg['backbone_lr'])
        optimizer = torch.optim.AdamW([dict(name=name, params=params, lr=rates[name])
            for name, params in groups.items()], weight_decay=.01)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        losses, diagnostics = [], []
        optimizer.zero_grad(set_to_none=True)
        for _ in range(4):
            image = torch.rand(2,3,192,192,device='cuda')
            target = torch.rand_like(image)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['precision']=='bf16-mixed'):
                restored, stats = model(image, return_aux=True)
                loss = F.l1_loss(restored.float(), target.float())
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite synthetic reconstruction loss')
            (loss/4).backward()
            losses.append(float(loss.detach()))
            diagnostics.append({key: float(value) for key, value in stats.items()})
        bad = [name for name, p in model.named_parameters()
               if model.is_adapter_parameter(name) and (p.grad is None or not torch.isfinite(p.grad).all())]
        if bad:
            raise RuntimeError(f'New parameter gradients are absent/nonfinite: {bad}')
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], float('inf'), error_if_nonfinite=True)
        optimizer.step()  # One synthetic, disposable Adam update; nothing is saved.
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('Nonfinite parameter after synthetic update')
        torch.cuda.synchronize()
        layer = model.get_submodule(TARGET)
        record = dict(arm=cfg['arm'], passed=True, losses=losses,
            seconds_per_microbatch=(time.perf_counter()-start)/4,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            new_parameters=sum(p.numel() for n,p in model.named_parameters() if model.is_adapter_parameter(n)),
            optimizer_groups={name: dict(lr=rates[name], parameters=sum(p.numel() for p in params))
                              for name, params in groups.items()},
            gradient_norm=float(norm), diagnostics=diagnostics,
            cache_bytes=layer.geometry.bytes, cache_hits=layer.geometry.hits,
            note='Synthetic L1 workload; short startup timing includes warmup/checks; not an epoch-speed estimate.')
        records.append(record)
        print(f'PASS {cfg["arm"]}: new={record["new_parameters"]}, '
              f'peak_allocated={record["peak_allocated_mib"]:.0f} MiB', flush=True)
        del optimizer, model, image, target, restored, stats, loss, groups, layer
        gc.collect()
        torch.cuda.empty_cache()
    if file_digest(jobs[0]['official']) != original_sha:
        raise RuntimeError('Official checkpoint changed during preflight')
    proof = dict(protocol=protocol(jobs[0]), passed=True, records=records,
                 official_unchanged=True, trained_weights_saved=False)
    atomic_json(path, proof)
    return proof
