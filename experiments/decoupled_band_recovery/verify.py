"""Real-checkpoint init/gradient/memory check. NO optimizer or weight updates."""
import argparse
import gc
import json
from pathlib import Path
import time

import torch

from .loading import load_source
from .model import AdaIR
from .operators import ARMS
from .run import ROOT
from experiments.coherent_band_recovery.local_audit import state_digest
from experiments.coherent_band_recovery.training import datasets,optimizer_groups
from experiments.frequency_interaction_audit import select_indices,save_image,write_csv
from experiments.local_band_transfer_v2.diagnose import examples,image_metrics
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,file_digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt",type=Path,default=ROOT/"experiment_results/coherent_band_recovery/diagnose-local-paused-v1/inputs/phase7.ckpt")
    p.add_argument("--source-backbone",type=Path,help="Relocated V2 source; content SHA256 remains mandatory")
    p.add_argument("--train-root",type=Path,default=ROOT/"data_reduced/Train")
    p.add_argument("--lists-root",type=Path,default=ROOT/"data_reduced/lists")
    p.add_argument("--batch-size",type=int,default=1,help="Bounded backward memory check only, not formal training")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--skip-examples",action="store_true")
    args=p.parse_args()
    if args.batch_size<1:raise ValueError("Use a positive benchmark batch size")
    if args.output.exists():raise FileExistsError("Use a new verification output")
    if args.device=="cuda":
        from experiments.local_band_transfer_v2.run import check_gpu_idle
        check_gpu_idle()
    device=torch.device(args.device);torch.set_num_threads(2);torch.manual_seed(20261202)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True,warn_only=True)
    digest=file_digest(args.ckpt);source,meta=load_source(args.ckpt,args.source_backbone)
    source.eval().requires_grad_(False);source_before=state_digest(source)
    cfg=dict(seed=20261201,patch_size=192,samples_per_epoch=3072,train_root=str(args.train_root.resolve()),lists_root=str(args.lists_root.resolve()))
    _,val=datasets(cfg);samples=[]
    for index in select_indices(val.base.sample_ids,[1,3,4,5,6],1,6132026):
        record=val.base.sample_ids[index];_,x,y=val.base[index]
        samples.append((dict(cohort="validation_crop",task=TASK_NAMES[record["de_type"]],image=str(record["clean_id"])),x[None],y[None]))
    if not args.skip_examples:samples.extend(examples(ROOT.parent/"data/test"))
    args.output.mkdir(parents=True);rows=[];cache={}
    source.to(device)
    with torch.inference_mode():
        for index,(sample,x,y) in enumerate(samples):
            x,y=x.to(device),y.to(device)
            native=source(x).float();source.set_intervention("fixed_weights")
            base=source(x).float();source.set_intervention("native")
            cache[index]=(native.cpu(),base.cpu())
            for name,output in (("source_v3_native",native),("common_base_v3_off",base)):
                rows.append(dict(**sample,arm=name,**image_metrics(x,y,output,native,sample.get("roi"))))
    source.cpu();gc.collect()
    if device.type=="cuda":torch.cuda.empty_cache()
    report=dict(status="running",source=str(args.ckpt.resolve()),source_sha256=digest,source_metadata=meta,device=args.device,
        optimizer_steps=0,efficacy_claim=False,common_start="source V3 with old spatial innovation OFF; not native V3",arms={})
    report["implementation_sha256"]={name:file_digest(Path(__file__).with_name(name)) for name in ("model.py","operators.py","loading.py","verify.py")}
    for arm in ARMS:
        torch.manual_seed(cfg["seed"])
        net=AdaIR(source,arm=arm).eval().requires_grad_(False)
        before=state_digest(net);net.to(device);gaps=[]
        with torch.inference_mode():
            for index,(sample,x,y) in enumerate(samples):
                x,y=x.to(device),y.to(device);native,base=(t.to(device) for t in cache[index])
                output=net(x).float();gap=float((output-base).abs().max());gaps.append(gap)
                if gap>2e-5:raise RuntimeError(f"Non-neutral start: {arm}: {gap}")
                rows.append(dict(**sample,arm=arm,max_abs_gap_vs_common_base=gap,**image_metrics(x,y,output,native,sample.get("roi"))))
                if sample["cohort"]=="historical_test_illustration":
                    x0,y0,x1,y1=sample["roi"]
                    save_image(args.output/"images"/sample["image"]/(arm+"-roi.png"),output[...,y0:y1,x0:x1])
        _,trainability=optimizer_groups(net,5e-6,5e-5)
        gradient={};resource={}
        if arm!="base":
            _,x,y=samples[0]
            x,y=x.repeat(args.batch_size,1,1,1).to(device),y.repeat(args.batch_size,1,1,1).to(device)
            if device.type=="cuda":torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter()
            with torch.autocast(device.type,dtype=torch.bfloat16):loss=(net(x).float()-y).abs().mean()
            loss.backward()
            if device.type=="cuda":torch.cuda.synchronize()
            elapsed=time.perf_counter()-started
            for level in (1,2,3):
                op=getattr(net.backbone,f"fre{level}").spatial
                score=float(op.score[-1].weight.grad.float().norm())
                values=[float(v[-1].weight.grad.float().norm()) for v in op.values]
                if not score>0:raise RuntimeError("Dead reference readout")
                if arm.startswith("decoupled_") and not all(n>0 for n in values):raise RuntimeError("Dead decoupled value readout")
                if arm=="coupled_local" and any(n!=0 for n in values):raise RuntimeError("Coupled zero-init control no longer matches formula")
                gradient[f"fre{level}"]=dict(score_readout_norm=score,value_readout_norms=values)
            if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None):raise RuntimeError("Nonfinite backward")
            resource=dict(batch=args.batch_size,patch=192,precision="BF16_training_FP32_L1",forward_backward_seconds=elapsed,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None,
                limitation="Single forward/backward, no optimizer/data-loader/checkpoint overhead; not epoch ETA")
            net.zero_grad(set_to_none=True)
        net.cpu()
        if state_digest(net)!=before:raise RuntimeError("Weights changed during verification")
        report["arms"][arm]=dict(parameters=sum(p.numel() for p in net.parameters()),max_abs_gap_vs_common_base=max(gaps),
            trainability=trainability,first_gradients=gradient,resource_check=resource,state_unchanged=True)
        write_csv(args.output/"initialization.csv",rows);atomic_json(args.output/"report.json",report)
        print(f"VERIFIED {arm}: neutral max-gap {max(gaps):.3g}; gradients={gradient}",flush=True)
        del net;gc.collect()
        if device.type=="cuda":torch.cuda.empty_cache()
    if state_digest(source)!=source_before or file_digest(args.ckpt)!=digest:raise RuntimeError("Source changed")
    counts={report["arms"][a]["parameters"] for a in ARMS[1:]}
    if len(counts)!=1:raise RuntimeError("Capacity mismatch")
    report.update(status="complete",source_unchanged=True,verification_source_sha256=file_digest(__file__))
    atomic_json(args.output/"report.json",report)


if __name__=="__main__":main()
