"""Explicit GPU preflight, invoked by the user's offline launcher only."""
import copy
import gc
import hashlib
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from evaluate_experiment import clean_state_dict
from train_experiment import build_parser
from experiments.spatial_frequency.model import AdaIR as Carrier
from experiments.multiscale_tksa.data import TASKS,TASK_IDS
from utils.cart_backbone_scope import cart_backbone_trainable,is_cart_main_backbone_parameter
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR
from .data import PairedDataset
from .losses import aligned_pair,relation_alignment,bounded_auxiliary_weight


def run(cfg,path):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for preflight')
    mixed=cfg['precision']=='bf16-mixed'
    if mixed and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported')
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Carrier changed')
    args=build_parser().parse_args([])
    args.de_type=list(TASKS);args.seed=20261013;args.validation_fraction=.1;args.patch_size=192
    args.samples_per_epoch=3072;args.five_task_profile='uniform_five';args.encoder_study_arm=cfg['arm']
    args.dataset_split='validation';validation=PairedDataset(args)
    if len(validation)!=cfg['validation_cases']:raise RuntimeError('Validation inventory changed')
    train_args=copy.copy(args);train_args.dataset_split='train';train_args.encoder_study_arm='aligned'
    train_args.initial_sampler_epoch=cfg['source_epoch'];training=PairedDataset(train_args)
    # Real paired microbatch: same GT crop and augmentation, separate rain/noise inputs.
    keys=list(training.sampler);start=next(i for i,key in enumerate(keys) if key[3]==1)
    pair=[training[key] for key in keys[start:start+2]]
    assert pair[0][0][1]==3 and pair[1][0][1]==1 and torch.equal(pair[0][2],pair[1][2])
    batch_image=torch.stack([s[1] for s in pair]).cuda();batch_target=torch.stack([s[2] for s in pair]).cuda()
    samples=[]
    for task in TASK_IDS:
        indices=[i for i,s in enumerate(validation.sample_ids) if s['de_type']==task]
        index=min(indices,key=lambda i:hashlib.sha256(f"encoder-init:{validation.sample_ids[i]['clean_id']}".encode()).digest())
        _,x,y=validation[index];samples.append((task,x[None].cuda(),y[None].cuda()))
    weights=clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True))
    donor=Carrier(configuration='spatial_frequency_dual').eval().cuda();donor.load_state_dict(weights)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):
        outputs=[donor(x).float().clamp(0,1) for _,x,_ in samples]
    del donor;gc.collect();torch.cuda.empty_cache()
    torch.manual_seed(20261013)
    model=AdaIR(configuration='invariant_encoder_'+cfg['arm']);model.load_state_dict(weights,strict=False);model=model.eval().cuda()
    records=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):
        for (task,x,y),expected in zip(samples,outputs):
            initial=model(x).float().clamp(0,1);torch.testing.assert_close(initial,expected,atol=1e-6,rtol=1e-5)
            model.set_fusion_progress(1.);pure=model(x).float().clamp(0,1)
            psnr=lambda value:float(-10*(value-y).square().mean().clamp_min(1e-12).log10())
            model.set_audit_mode('oracle');oracle=model(x,oracle_clean=y).float().clamp(0,1);model.set_audit_mode('native')
            records.append(dict(task=task,source_psnr=psnr(expected),pure_initial_psnr=psnr(pure),
                oracle_initial_psnr=psnr(oracle),oracle_delta_vs_native=psnr(oracle)-psnr(pure)))
            model.set_fusion_progress(0.)
    del samples,outputs,validation,training;gc.collect();torch.cuda.empty_cache()
    groups={k:[] for k in ('frequency_shared','new_modules','main_backbone')}
    for name,p in model.named_parameters():
        p.requires_grad_((cart_backbone_trainable(name,'all') or model.is_adapter_parameter(name) or model.is_frequency_parameter(name))
                         and not model.is_permanently_frozen_parameter(name))
        if p.requires_grad:
            key='new_modules' if model.is_adapter_parameter(name) else 'main_backbone' if is_cart_main_backbone_parameter(name) else 'frequency_shared'
            groups[key].append(p)
    rates=dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
    optimizer=torch.optim.AdamW([dict(name=n,params=p,lr=rates[n]) for n,p in groups.items()],weight_decay=.01)
    model.set_fusion_progress(1.);model.train();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    begin=time.perf_counter();losses=[]
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):
            if cfg['arm']=='aligned':
                out,features=model(batch_image,return_features=True);aux=relation_alignment(model,features,batch_target)
            else:out=model(batch_image);aux=out.new_zeros((),dtype=torch.float32)
            rec=F.l1_loss(out.float(),batch_target)
            weight=bounded_auxiliary_weight(rec,aux,cfg['relation_weight'],1.) if cfg['arm']=='aligned' else 0.
            loss=rec+weight*aux
        loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],float('inf'),error_if_nonfinite=True)
        if step==3 and cfg['arm'] in ('match','aligned'):
            for name,p in model.named_parameters():
                if any(name.startswith(t+'.structure') for t in model.targets):
                    if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum()==0:raise RuntimeError('No finite matching gradient: '+name)
        losses.append(float(loss.detach()));optimizer.step()
    torch.cuda.synchronize()
    result=dict(passed=True,study_fingerprint=cfg['study_fingerprint'],source_sha256=cfg['source_sha256'],
        initialization=records,scope='One fixed validation crop per task; oracle relation injection is diagnostic, not a performance prediction',
        paired_gt_identical=True,losses=losses,gradient_norm=float(norm),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,seconds_per_disposable_step=(time.perf_counter()-begin)/4,
        encoder_unfrozen=all(p.requires_grad for n,p in model.named_parameters() if n.startswith('encoder_')),
        weights_saved=False,note='Four disposable real paired batch2 updates, no formal training; formal launch reloads the source.')
    atomic_json(path,result);print('Encoder preflight:',result,flush=True)
    del model,optimizer,groups;gc.collect();torch.cuda.empty_cache()
