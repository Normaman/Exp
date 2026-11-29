"""Short synthetic GPU check, never saves training weights."""
import gc
import time
import torch
import torch.nn.functional as F
from evaluate_experiment import clean_state_dict
from utils.cart_backbone_scope import cart_backbone_trainable,is_cart_main_backbone_parameter
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR
from net.model_frequency_expert_ablation import AdaIR as OfficialReference
from experiments.cross_scale_encoder.model import AdaIR as TrainedCarrier


def protocol(cfg):
    return {key:cfg[key] for key in ('source_sha256','official_sha256','initial_sha256','precision','lr','backbone_lr','new_module_lr','replacement_updates')}


def run(jobs,path):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for GPU preflight')
    if jobs[0]['precision']=='bf16-mixed' and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported')
    torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False
    original=file_digest(jobs[0]['official'])
    if original!=jobs[0]['official_sha256']:raise RuntimeError('Official checkpoint changed')
    weights=clean_state_dict(torch.load(jobs[0]['official'],map_location='cpu',weights_only=False,mmap=True))
    reference=OfficialReference(configuration='original').eval().requires_grad_(False)
    reference.load_state_dict(weights)
    reference=reference.cuda()  # The real trainer retains this model after initial validation.
    initial_path=jobs[0]['initial_checkpoint']
    if file_digest(initial_path)!=jobs[0]['initial_sha256']:raise RuntimeError('Initial carrier changed')
    initial=clean_state_dict(torch.load(initial_path,map_location='cpu',weights_only=False,mmap=True))
    carrier=TrainedCarrier(configuration='cross_scale_encoder_cross').eval().requires_grad_(False)
    carrier.load_state_dict(initial);carrier=carrier.cuda()
    probe=torch.rand(1,3,32,48,generator=torch.Generator().manual_seed(42)).cuda()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=jobs[0]['precision']=='bf16-mixed'):
        initial_output=carrier(probe)
    del carrier
    gc.collect();torch.cuda.empty_cache()
    records=[]
    for cfg in jobs:
        torch.manual_seed(20261013)
        model=AdaIR(configuration='qurec_main_'+cfg['arm']);model.load_state_dict(initial,strict=False)
        for name,p in model.named_parameters():
            p.requires_grad_((cart_backbone_trainable(name,'all') or model.is_adapter_parameter(name) or model.is_frequency_parameter(name)) and not model.is_permanently_frozen_parameter(name))
        model=model.cuda().train();groups={k:[] for k in ('frequency_shared','new_modules','main_backbone')}
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16-mixed'):
            prediction=model(probe)
            torch.testing.assert_close(prediction,initial_output,atol=1e-6,rtol=1e-5)
            initial_error=float((prediction.float()-initial_output.float()).abs().max())
        del prediction
        model.set_replacement_progress(1.)
        for name,p in model.named_parameters():
            if p.requires_grad:
                key='new_modules' if model.is_adapter_parameter(name) else 'main_backbone' if is_cart_main_backbone_parameter(name) else 'frequency_shared'
                groups[key].append(p)
        rates=dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
        optimizer=torch.optim.AdamW([dict(name=k,params=v,lr=rates[k]) for k,v in groups.items() if v],weight_decay=.01)
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        losses=[];optimizer.zero_grad(set_to_none=True)
        generator=torch.Generator(device='cuda').manual_seed(20261013)
        for _ in range(4):
            image=torch.rand(2,3,192,192,device='cuda',generator=generator)
            target=torch.rand(image.shape,device='cuda',generator=generator)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16-mixed'):
                restored=model(image);loss=F.l1_loss(restored.float(),target.float())
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            (loss/4).backward();losses.append(float(loss.detach()))
        # Output projections are zero initially: upstream new parameters start learning after their first update.
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],float('inf'),error_if_nonfinite=True)
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        # Zero output head learns first, calibration strengths next, then memory
        # banks. Inspect the third backward, rather than rejecting expected zeros.
        for _ in range(2):
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16-mixed'):
                restored,stats=model(image,return_aux=True);loss=F.l1_loss(restored.float(),target.float())
            loss.backward()
            if _==0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],float('inf'),error_if_nonfinite=True)
                optimizer.step();optimizer.zero_grad(set_to_none=True)
        for name,p in model.named_parameters():
            if model.is_adapter_parameter(name) and (p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum()==0):
                raise RuntimeError('Missing/nonfinite/zero context/fusion gradient: '+name)
        norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],float('inf'),error_if_nonfinite=True)
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):raise RuntimeError('Nonfinite synthetic parameter update')
        torch.cuda.synchronize()
        record=dict(arm=cfg['arm'],passed=True,losses=losses,gradient_norm=float(norm),
            initial_carrier_max_abs_error=initial_error,
            new_gradient_norms={n:float(p.grad.detach().float().norm()) for n,p in model.named_parameters()
                                if model.is_adapter_parameter(n) and p.grad is not None},
            branch_statistics={key:float(value) for key,value in stats.items() if value.numel()==1},
            pure_attention=True,
            new_parameters=sum(p.numel() for n,p in model.named_parameters() if model.is_adapter_parameter(n)),
            peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
            short_seconds_per_batch=(time.perf_counter()-start)/6,
            note='Fixed official reference resident on GPU; four accumulated synthetic batches then two backwards; three disposable updates, not epoch throughput.')
        records.append(record);print('GPU preflight:',record,flush=True)
        del optimizer,model,groups,image,target,restored,loss;gc.collect();torch.cuda.empty_cache()
    if file_digest(initial_path)!=jobs[0]['initial_sha256']:raise RuntimeError('Initial carrier changed')
    if file_digest(jobs[0]['official'])!=original:raise RuntimeError('Official checkpoint changed')
    atomic_json(path,dict(protocol=protocol(jobs[0]),passed=True,records=records,
                          trained_weights_saved=False,official_unchanged=True))
    del reference
    gc.collect();torch.cuda.empty_cache()
