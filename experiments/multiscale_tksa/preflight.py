"""Disposable GPU steps and real five-task data checks; never saves weights."""
import gc
import time
from argparse import Namespace
import torch
import torch.nn.functional as F
from evaluate_experiment import clean_state_dict
from train_experiment import build_parser
from utils.cart_backbone_scope import cart_backbone_trainable,is_cart_main_backbone_parameter
from utils.dataset_utils import validation_group_key
from utils.evaluation_progress import atomic_json,file_digest
from experiments.soft_tksa.model import AdaIR as Donor
from net.model_frequency_expert_ablation import AdaIR as Official
from .model import AdaIR
from .data import FiveTaskDataset,TASKS,TASK_IDS


def run(cfg,path):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for batch192 GPU preflight')
    mixed=cfg['precision']=='bf16-mixed'
    if mixed and not torch.cuda.is_bf16_supported():raise RuntimeError('GPU does not support BF16')
    args=build_parser().parse_args([])
    args.de_type=list(TASKS);args.seed=cfg['seed'];args.validation_fraction=.1
    args.patch_size=192;args.samples_per_epoch=3072;args.sampling_strategy='original_profile';args.dataset_split='train'
    args.five_task_profile=cfg['five_task_profile']
    train=FiveTaskDataset(args)
    args=Namespace(**vars(args));args.dataset_split='validation';validation=FiveTaskDataset(args)
    if len(validation)!=cfg['validation_cases']:raise RuntimeError('Validation inventory changed')
    train_groups={(s['de_type'],validation_group_key(s)) for s in train.sample_ids}
    validation_groups={(s['de_type'],validation_group_key(s)) for s in validation.sample_ids}
    if train_groups&validation_groups:raise RuntimeError('Training/validation scene overlap')
    draws=list(train.sampler)
    if len(draws)!=3072 or any(train.sample_ids[i]['de_type'] not in TASK_IDS for i,_,_ in draws):raise RuntimeError('Invalid five-task sampler')
    data=dict(train=train.summary(),validation=validation.summary(),scene_overlap=0)
    del train,validation
    if file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:raise RuntimeError('Donor changed')
    state=clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True))
    torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False
    donor=Donor(configuration='soft_tksa_soft').eval().cuda();donor.load_state_dict(state)
    probe=torch.rand(1,3,32,48,generator=torch.Generator().manual_seed(42)).cuda()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):expected=donor(probe)
    del donor;gc.collect();torch.cuda.empty_cache()
    model=AdaIR(configuration='multiscale_tksa_'+cfg['arm']);model.load_state_dict(state,strict=False)
    for name,p in model.named_parameters():
        p.requires_grad_(cart_backbone_trainable(name,'decoder_latent') or model.is_adapter_parameter(name) or model.is_frequency_parameter(name))
    model=model.eval().cuda()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):actual=model(probe)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    initial_error=float((actual.float()-expected.float()).abs().max())
    del actual,expected,probe
    reference=Official(configuration='original').eval().requires_grad_(False).cuda()
    reference.load_state_dict(clean_state_dict(torch.load(cfg['official_checkpoint'],map_location='cpu',weights_only=False,mmap=True)))
    groups={name:[] for name in ('frequency_shared','new_modules','main_backbone')}
    for name,p in model.named_parameters():
        if p.requires_grad:
            key='new_modules' if model.is_adapter_parameter(name) else 'main_backbone' if is_cart_main_backbone_parameter(name) else 'frequency_shared'
            groups[key].append(p)
    rates=dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
    optimizer=torch.optim.AdamW([dict(name=n,params=p,lr=rates[n]) for n,p in groups.items()],weight_decay=.01)
    model.train();model.set_multiscale_progress(1.)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    generator=torch.Generator(device='cuda').manual_seed(20261013);losses=[]
    for _ in range(4):
        image=torch.rand(2,3,192,192,device='cuda',generator=generator)
        target=torch.rand(image.shape,device='cuda',generator=generator)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):loss=F.l1_loss(model(image).float(),target.float())
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        (loss/4).backward();losses.append(float(loss.detach()))
    gradient_norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],float('inf'),error_if_nonfinite=True)
    mixer_gradients={n:float(p.grad.detach().float().norm()) for n,p in model.named_parameters() if n.endswith('.mixture_logits') and p.grad is not None}
    expected_mixers=16 if cfg['arm']=='all' else 1
    if len(mixer_gradients)!=expected_mixers or any(v==0 for v in mixer_gradients.values()):raise RuntimeError('Missing sparse-mixture gradients')
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):raise RuntimeError('Nonfinite disposable Adam update')
    torch.cuda.synchronize()
    proof=dict(passed=True,study_fingerprint=cfg['study_fingerprint'],source_sha256=cfg['source_sha256'],data=data,
        initial_donor_max_abs_error=initial_error,losses=losses,gradient_norm=float(gradient_norm),
        mixture_gradient_norms=mixer_gradients,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
        seconds_per_synthetic_microbatch=(time.perf_counter()-start)/4,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()),weights_saved=False,
        note='Synthetic pure-TKSA 4 accumulated microbatches and 1 disposable Adam update; official reference resident; not full-epoch throughput.')
    atomic_json(path,proof);print('Multiscale preflight:',proof,flush=True)
    del model,reference,optimizer,groups;gc.collect();torch.cuda.empty_cache()
