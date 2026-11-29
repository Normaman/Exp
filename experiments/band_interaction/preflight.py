"""Real initialization damage and disposable synthetic GPU optimization."""
import gc
import hashlib
import time
from argparse import Namespace
import torch
import torch.nn.functional as F
from evaluate_experiment import clean_state_dict
from train_experiment import build_parser
from utils.cart_backbone_scope import cart_backbone_trainable,is_cart_main_backbone_parameter
from utils.evaluation_progress import atomic_json,file_digest
from experiments.spatial_frequency.model import AdaIR as Donor
from net.model_frequency_expert_ablation import AdaIR as Official
from experiments.multiscale_tksa.data import FiveTaskDataset,TASKS,TASK_IDS
from .model import AdaIR


def run(cfg,path):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for GPU preflight')
    mixed=cfg['precision']=='bf16-mixed'
    if mixed and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported')
    args=build_parser().parse_args([])
    args.de_type=list(TASKS);args.seed=20261013;args.validation_fraction=.1;args.patch_size=192
    args.samples_per_epoch=3072;args.five_task_profile=cfg['five_task_profile'];args.dataset_split='validation'
    validation=FiveTaskDataset(args)
    if len(validation)!=cfg['validation_cases']:raise RuntimeError('Validation inventory changed')
    samples=[]
    for task in TASK_IDS:
        indices=[i for i,s in enumerate(validation.sample_ids) if s['de_type']==task]
        indices.sort(key=lambda i:hashlib.sha256(f"sf-init:{validation.sample_ids[i]['clean_id']}".encode()).digest())
        index=indices[0];_,x,y=validation[index]
        samples.append((task,str(validation.sample_ids[index]['clean_id']),x[None].cuda(),y[None].cuda()))
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Donor changed')
    weights=clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True))
    torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False
    donor=Donor(configuration='spatial_frequency_dual').eval().cuda();donor.load_state_dict(weights)
    reference_outputs=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):
        for task,name,x,y in samples:reference_outputs.append(donor(x).float().clamp(0,1))
    del donor;gc.collect();torch.cuda.empty_cache()
    torch.manual_seed(20261013)
    model=AdaIR(configuration='band_interaction_'+cfg['arm']);model.load_state_dict(weights,strict=False);model=model.eval().cuda()
    initialization=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):
        for (task,name,x,y),expected in zip(samples,reference_outputs):
            initial=model(x).float().clamp(0,1)
            torch.testing.assert_close(initial,expected,atol=1e-6,rtol=1e-5)
            model.set_fusion_progress(1.)
            raw=model(x).float().clamp(0,1)
            psnr=lambda out:float(-10*(out-y).square().mean().clamp_min(1e-12).log10())
            initialization.append(dict(task=task,image=name,source_psnr=psnr(expected),raw_phase1_psnr=psnr(raw),
                raw_delta_psnr=psnr(raw)-psnr(expected),phase0_max_error=float((initial-expected).abs().max())))
            model.set_fusion_progress(0.)
    # The probes mutate only migration buffers; formal training reloads source weights.
    model.set_fusion_progress(1.)
    del reference_outputs,samples,validation;gc.collect();torch.cuda.empty_cache()
    official=Official(configuration='original').eval().requires_grad_(False).cuda()
    official.load_state_dict(clean_state_dict(torch.load(cfg['official_checkpoint'],map_location='cpu',weights_only=False,mmap=True)))
    groups={k:[] for k in ('frequency_shared','new_modules','main_backbone')}
    for name,p in model.named_parameters():
        p.requires_grad_((cart_backbone_trainable(name,'decoder_latent') or model.is_adapter_parameter(name) or model.is_frequency_parameter(name))
                         and not model.is_permanently_frozen_parameter(name))
        if p.requires_grad:
            key='new_modules' if model.is_adapter_parameter(name) else 'main_backbone' if is_cart_main_backbone_parameter(name) else 'frequency_shared'
            groups[key].append(p)
    rates=dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
    optimizer=torch.optim.AdamW([dict(name=n,params=p,lr=rates[n]) for n,p in groups.items()],weight_decay=.01)
    generator=torch.Generator(device='cuda').manual_seed(20261013)
    image=torch.rand(2,3,192,192,device='cuda',generator=generator);target=torch.rand(image.shape,device='cuda',generator=generator)
    model.train();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter();losses=[]
    # New output maps, then relation gates, then memory banks start learning.
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):loss=F.l1_loss(model(image).float(),target)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite synthetic loss')
        loss.backward();losses.append(float(loss.detach()))
        norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],float('inf'),error_if_nonfinite=True)
        if step==3 and cfg['arm']!='control':
            for name,p in model.named_parameters():
                if ('.frequency_refine.intra.' in name or '.frequency_refine.exchange.' in name) and (p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum()==0):
                    raise RuntimeError('Missing/nonfinite/zero fusion gradient: '+name)
        optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):raise RuntimeError('Nonfinite disposable update')
    torch.cuda.synchronize()
    record=dict(passed=True,study_fingerprint=cfg['study_fingerprint'],source_sha256=cfg['source_sha256'],
        initialization=initialization,initialization_scope='One fixed validation patch per task, not a final-performance prediction',
        losses=losses,gradient_norm=float(norm),peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,seconds_per_disposable_step=(time.perf_counter()-start)/4,
        new_fusion_parameters=sum(p.numel() for n,p in model.named_parameters() if '.frequency_refine.intra.' in n or '.frequency_refine.exchange.' in n),
        total_parameters=sum(p.numel() for p in model.parameters()),weights_saved=False,
        note='Four disposable synthetic batch2/192 updates, no formal training; steady accumulation4 throughput may differ.')
    atomic_json(path,record);print('Band-interaction preflight:',record,flush=True)
    del model,official,optimizer,groups;gc.collect();torch.cuda.empty_cache()
