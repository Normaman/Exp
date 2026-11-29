"""Short implementation preflight, no optimizer steps or trained checkpoints."""
import argparse
import gc
import inspect
import json
from pathlib import Path

import torch
from experiments.official_msfn.run import ensure_gpu_idle
from net.model_frequency_expert_ablation import AdaIR as Official
from train_experiment import load_model_weights
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR,TARGET
from .run import parser as run_parser,configuration,train_command
from .runtime import ROOT,register,source_digest,training_data_digest
from .train import ReferenceExperiment,intervention


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--output',type=Path,default=ROOT/'experiment_results/reference_recovery_preflight/checks.json')
    args=parser.parse_args();torch.set_num_threads(2)
    if args.device=='cuda':ensure_gpu_idle()
    torch.manual_seed(20261027)
    weight_path=ROOT/'ckpt/adair5d.ckpt';weights=load_model_weights(weight_path)
    # Synthetic tensors verify implementation; no test-set examples tune settings.
    image=torch.rand(1,3,192,192,device=args.device)
    original=Official(configuration='original').to(args.device).eval()
    original.load_state_dict(weights,strict=True)
    with torch.no_grad():expected=original(image)
    del original
    rows=[]
    for arm in ('structure','compatible','contribution'):
        model=AdaIR(configuration='reference_recovery_'+arm).to(args.device).eval()
        model.load_state_dict(weights,strict=False)
        with torch.no_grad():
            initial=model(image);difference=float((initial-expected).abs().max())
            if difference!=0:raise RuntimeError(f'Initial migration changed output: {arm}, {difference}')
            model.set_reference_progress(1.)
            native=model(image);effects={}
            for mode in ('bypass','uniform','shuffle'):
                with intervention(model,mode):changed=model(image)
                effects[mode]=float((changed-native).square().mean().sqrt())
                if not effects[mode]>1e-6:raise RuntimeError(f'Reference path has negligible synthetic effect: {arm}, {mode}')
        rows.append(dict(arm=arm,parameters=sum(p.numel() for p in model.parameters()),
            new_parameters=sum(p.numel() for n,p in model.named_parameters() if model.is_adapter_parameter(n)),
            initial_max_error=difference,active_mix_output_rms=effects))
        del model
    del weights,image,expected;gc.collect()
    if args.device=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    import train_experiment as shared
    register();options=run_parser().parse_args([])
    cfg=configuration(options,'contribution',source_digest(),training_data_digest(),file_digest(weight_path))
    p=shared.build_parser();p.add_argument('--study-config',type=Path)
    cli=p.parse_args(train_command(cfg,Path('/tmp/reference-preflight-not-written.json'))[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',
                 cart_backbone_learning_rate='cart_backbone_lr')
    kwargs={}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(cli,key):kwargs[name]=getattr(cli,key)
        elif param.default is inspect.Parameter.empty:raise RuntimeError(name)
    model=ReferenceExperiment(**kwargs,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
        lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],
        source_sha256=cfg['source_sha256'],training_data_sha256=cfg['training_data_sha256'],
        official_sha256=cfg['official_sha256'],training_precision='bf16-mixed').to(args.device).train()
    model._optimizer_successful_steps=384;model._optimizer_attempted_steps=384
    model.net.set_reference_progress(1.);logged={}
    model.log=lambda *a,**kw:None
    model.log_dict=lambda values,**kw:logged.update({k:float(v.detach()) if isinstance(v,torch.Tensor) else v for k,v in values.items()})
    batch=((['synthetic-a','synthetic-b'],torch.tensor([2,3])),
           torch.rand(2,3,192,192,device=args.device),torch.rand(2,3,192,192,device=args.device))
    with torch.autocast(args.device,dtype=torch.bfloat16):loss=model.training_step(batch,0)
    loss.backward()
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise RuntimeError('Nonfinite full-size backward')
    if logged['train_aux_to_reconstruction']>.10001:raise RuntimeError('Gradient cap exceeded')
    peak=torch.cuda.max_memory_allocated() if args.device=='cuda' else None
    result=dict(official_initialization=rows,full_size_bf16_backward='passed; batch2 crop192',
        diagnostics=logged,peak_allocated_mib=peak/2**20 if peak is not None else None,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        note='Synthetic implementation check only; output changes do not establish better restoration. '
             'Peak excludes unallocated AdamW moment buffers.',optimizer_steps=0,formal_training_started=False)
    atomic_json(args.output,result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
