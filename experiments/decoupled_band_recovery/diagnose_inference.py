"""Resumable FP32 inference audit, including CPU-only low-memory servers.

Never updates a parameter or training file. Reference-only/value-only probes
remove terms of the V4 update, not the surrounding trained carrier/backbone.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch

from experiments.coherent_band_recovery.local_audit import state_digest
from experiments.coherent_band_recovery.model import AdaIR as V3
from experiments.coherent_band_recovery.training import datasets, identity
from experiments.local_band_transfer_v2.model import AdaIR as V2
from train_experiment import batch_ssim
from utils.dataset_utils import TASK_NAMES, validation_group_key
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR

ROOT=Path(__file__).resolve().parents[2]
HAZE_MODES=("common_base","native","off","without_reference","identity_values")
REFERENCE_MODES=("common_base","native","off","fixed_references","image_shared","shuffle_scores","identity_values")


@contextmanager
def probe(net,mode):
    """without_reference retains A*R, unlike fixed_references (A0*R)."""
    resets=[]
    try:
        for level in (1,2,3):
            op=getattr(net.backbone,f"fre{level}").spatial
            old=op.audit;op.audit="native" if mode=="without_reference" else mode
            resets.append(lambda op=op,old=old:setattr(op,"audit",old))
            if mode=="without_reference":
                existed="probabilities" in op.__dict__;previous=op.__dict__.get("probabilities")
                original=op.probabilities
                def probabilities(state,guide,original=original):
                    probability,_=original(state,guide)
                    return probability,probability
                op.probabilities=probabilities
                def reset(op=op,e=existed,p=previous):
                    if e:op.__dict__["probabilities"]=p
                    else:op.__dict__.pop("probabilities",None)
                resets.append(reset)
        yield
    finally:
        for reset in reversed(resets):reset()


def load_models(checkpoint,phase7_path=None,source_backbone=None,lists_root=None):
    """Mmap optimizer-bearing snapshots; strict-load complete model states.

    No original V2 weights need be materialized: the full V3 snapshot overwrites
    its carrier. Original recipe/code/source checks remain mandatory.
    """
    saved=torch.load(checkpoint,map_location="cpu",weights_only=False,mmap=True)
    cfg=saved["hyper_parameters"]["cfg"]
    if cfg.get("arm")!="decoupled_local" or saved.get("decoupled_recipe_sha256")!=identity(cfg):
        raise RuntimeError("Requires an unmodified decoupled_local checkpoint/recipe")
    for name,digest in cfg["code_sha256"].items():
        if file_digest(ROOT/name)!=digest:raise RuntimeError(f"Training implementation changed: {name}")
    for name,digest in cfg["lists_sha256"].items():
        if file_digest(Path(lists_root or cfg["lists_root"])/name)!=digest:raise RuntimeError("Dataset list changed")
    phase7_path=Path(phase7_path or cfg["init_ckpt"])
    if file_digest(phase7_path)!=cfg["source_sha256"]:raise RuntimeError("V3 checkpoint changed")
    phase7=torch.load(phase7_path,map_location="cpu",weights_only=False,mmap=True)
    original=phase7["hyper_parameters"]["cfg"]
    if original.get("arm")!="haar" or phase7.get("coherent_recipe_sha256")!=identity(original):
        raise RuntimeError("Invalid source provenance")
    for name,digest in original["code_sha256"].items():
        if file_digest(ROOT/name)!=digest:raise RuntimeError(f"Historical implementation changed: {name}")
    backbone=Path(source_backbone or cfg.get("source_backbone",original["init_ckpt"]))
    if file_digest(backbone)!=original["source_sha256"]:raise RuntimeError("Original V2 source changed")
    carrier=V2(decoder=True,configuration="fre_replace_v2_proposal")
    source=V3(carrier,basis="haar",writeback="direct",row_chunk=cfg["row_chunk"])
    del carrier;gc.collect()
    source.load_state_dict({k.removeprefix("net."):v for k,v in phase7["state_dict"].items()},strict=True)
    reference=AdaIR(source,arm="base",row_chunk=cfg["row_chunk"]).eval().requires_grad_(False)
    net=AdaIR(source,arm=cfg["arm"],row_chunk=cfg["row_chunk"])
    net.load_state_dict({k.removeprefix("net."):v for k,v in saved["state_dict"].items()},strict=True)
    if "inference_export" in saved and state_digest(net)!=saved["inference_export"]["model_state_sha256"]:
        raise RuntimeError("Exported model tensor fingerprint differs")
    epoch=int(saved["epoch"])+1
    del saved,phase7,source;gc.collect()
    return net.eval().requires_grad_(False),reference,cfg,epoch


def portable_samples(path,cfg,seed):
    saved=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
    if (saved.get("version")!=1 or saved.get("seed")!=seed or
            saved.get("training_recipe_sha256")!=identity(cfg) or saved.get("encoding")!="lossless_uint8_div255"):
        raise RuntimeError("Portable sample provenance differs")
    samples=saved["samples"];pairs=saved["pairs"]
    if pairs.dtype!=torch.uint8 or pairs.shape!=(len(samples),2,3,cfg["patch_size"],cfg["patch_size"]):
        raise RuntimeError("Unexpected portable input shape/type")
    from experiments.local_band_transfer_v2.cached_validation import content_identity
    lookup={s["dataset_index"]:i for i,s in enumerate(samples)}
    if len(lookup)!=len(samples):raise RuntimeError("Duplicate sample key")
    def read(index):
        position=lookup[index];x,y=pairs[position].float().div(255).unbind(0)
        if content_identity(x,y)!=samples[position]["content_sha256"]:raise RuntimeError("Input tensors changed")
        return None,x,y
    for s in samples:read(s["dataset_index"])
    return samples,read


def select_samples(dataset,seed):
    chosen=[]
    for task in (3,1,4):
        pool=[i for i,s in enumerate(dataset.base.sample_ids) if s["de_type"]==task]
        if task==1:pool=sorted(random.Random(seed).sample(pool,min(20,len(pool))))
        chosen.extend(pool)
    return chosen


def summarize(rows):
    by_image=defaultdict(dict)
    for r in rows:by_image[(r["task"],r["dataset_index"])][r["mode"]]=r
    groups=defaultdict(list)
    for (task,index),modes in by_image.items():
        if "native" not in modes or "common_base" not in modes:continue
        for mode,row in modes.items():
            groups[(task,mode)].append(dict(psnr=row["psnr"],ssim=row["ssim"],
                delta_native=row["psnr"]-modes["native"]["psnr"],
                delta_common_base=row["psnr"]-modes["common_base"]["psnr"]))
    return [dict(task=t,mode=m,count=len(v),**{k:statistics.mean(x[k] for x in v) for k in v[0]})
            for (t,m),v in sorted(groups.items())]


def outliers(rows):
    by_image=defaultdict(dict)
    for row in rows:
        if row["task"]=="dehaze":by_image[row["dataset_index"]][row["mode"]]=row
    changes=[]
    for index,modes in by_image.items():
        if not all(k in modes for k in ("common_base","native")):continue
        changes.append(dict(dataset_index=index,image=modes["native"]["image"],
                            delta=modes["native"]["psnr"]-modes["common_base"]["psnr"]))
    changes.sort(key=lambda r:r["delta"])
    if not changes:return {}
    deltas=[r["delta"] for r in changes]
    return dict(count=len(changes),mean_delta=statistics.mean(deltas),median_delta=statistics.median(deltas),
                negative_count=sum(v<0 for v in deltas),worst=changes[:10],
                mean_without_worst5=statistics.mean(deltas[5:]) if len(deltas)>5 else None,
                mean_without_worst10=statistics.mean(deltas[10:]) if len(deltas)>10 else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--phase7-ckpt",type=Path);p.add_argument("--source-backbone",type=Path)
    p.add_argument("--lists-root",type=Path);p.add_argument("--samples-bundle",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,default=20261203)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--pilot",action="store_true",help="Three FP32 timings + mmap loading check, no formal audit")
    args=p.parse_args()
    if args.threads<1:raise ValueError("Positive thread count required")
    if args.output.exists() and not args.resume:raise FileExistsError("Use a fresh output or --resume")
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    net,reference,cfg,epoch=load_models(args.ckpt,args.phase7_ckpt,args.source_backbone,args.lists_root)
    device=torch.device(args.device)
    if device.type=="cuda":
        from experiments.local_band_transfer_v2.run import check_gpu_idle
        check_gpu_idle()
    net.to(device);reference.to(device)
    before={"net":state_digest(net),"reference":state_digest(reference)}
    digest=file_digest(args.ckpt)
    if args.samples_bundle is not None:
        samples,read_sample=portable_samples(args.samples_bundle,cfg,args.seed)
    else:
        _,validation=datasets(cfg)
        indices=select_samples(validation,args.seed)
        samples=[dict(dataset_index=i,task=TASK_NAMES[validation.base.sample_ids[i]["de_type"]],
                      image=str(validation.base.sample_ids[i]["clean_id"]),scene=validation_group_key(validation.base.sample_ids[i])) for i in indices]
        read_sample=validation.__getitem__
    manifest=dict(checkpoint=str(args.ckpt.resolve()),checkpoint_sha256=digest,phase_epoch=epoch,
        training_recipe_sha256=identity(cfg),diagnostic_sha256=file_digest(__file__),seed=args.seed,
        device=args.device,precision="FP32_no_TF32",threads=args.threads,torch=str(torch.__version__),
        pilot=args.pilot,samples=samples,optimizer_steps=0,
        samples_bundle_sha256=file_digest(args.samples_bundle) if args.samples_bundle is not None else None,
        intervention_scope="all three scales; whole term removal, not one-scale causal attribution")
    manifest_path=args.output/"manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:raise RuntimeError("Diagnostic protocol changed")
    atomic_json(manifest_path,manifest)
    if args.pilot:
        _,x,y=read_sample(samples[0]["dataset_index"]);x=x[None].to(device)
        seconds=[]
        with torch.inference_mode():
            for _ in range(3):
                start=time.monotonic();z=net(x)
                if device.type=="cuda":torch.cuda.synchronize()
                seconds.append(time.monotonic()-start)
                if not torch.isfinite(z).all():raise RuntimeError("Nonfinite pilot output")
        if before!={"net":state_digest(net),"reference":state_digest(reference)}:raise RuntimeError("State changed")
        import resource
        result=dict(status="complete",pilot=True,seconds=seconds,mean_warm_seconds=statistics.mean(seconds[1:]),
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,optimizer_steps=0,
            estimated_full_forwards=sum(len(HAZE_MODES if s["task"]=="dehaze" else REFERENCE_MODES) for s in samples))
        atomic_json(args.output/"report.json",result);print("PILOT "+json.dumps(result),flush=True);return
    progress=args.output/"per_image.json"
    rows=json.loads(progress.read_text()) if args.resume and progress.exists() else []
    completed={(r["dataset_index"],r["mode"]) for r in rows}
    started=time.monotonic();passes=0
    for position,sample in enumerate(samples):
        modes=HAZE_MODES if sample["task"]=="dehaze" else REFERENCE_MODES
        if all((sample["dataset_index"],mode) in completed for mode in modes):continue
        _,x,y=read_sample(sample["dataset_index"]);x,y=x[None].to(device),y[None].to(device)
        for mode in modes:
            if (sample["dataset_index"],mode) in completed:continue
            start=time.monotonic()
            with torch.inference_mode():
                if mode=="common_base":prediction=reference(x)
                else:
                    with probe(net,mode):prediction=net(x)
                prediction=prediction.float().clamp(0,1)
                mse=(prediction-y).square().mean().clamp_min(1e-12)
                metrics=dict(psnr=float(-10*mse.log10()),ssim=float(batch_ssim(prediction,y)[0]))
            if not all(math.isfinite(v) for v in metrics.values()):raise RuntimeError("Nonfinite metrics")
            rows.append(dict(**sample,mode=mode,**metrics,seconds=time.monotonic()-start))
            completed.add((sample["dataset_index"],mode));passes+=1
            atomic_json(progress,rows)
            atomic_json(args.output/"report.json",dict(status="running",samples_total=len(samples),
                completed_rows=len(rows),summary=summarize(rows),haze_outliers=outliers(rows),
                optimizer_steps=0,elapsed_launch_seconds=time.monotonic()-started))
            print(f"AUDIT {position+1}/{len(samples)} {sample['task']} {mode} PSNR={metrics['psnr']:.6f} ({time.monotonic()-start:.2f}s)",flush=True)
    unchanged=before=={"net":state_digest(net),"reference":state_digest(reference)} and digest==file_digest(args.ckpt)
    if not unchanged:raise RuntimeError("Unexpected state/checkpoint mutation")
    atomic_json(args.output/"report.json",dict(status="complete",samples_total=len(samples),completed_rows=len(rows),
        summary=summarize(rows),haze_outliers=outliers(rows),optimizer_steps=0,state_and_checkpoint_unchanged=True,
        elapsed_launch_seconds=time.monotonic()-started,
        limitations=["Inference sensitivity, not trained ablation or official test scores",
                     "Off does not undo backbone updates; effects are not additive across nonlinear decoder stages",
                     "Reference recomputed on the current device, not mixed with other device metric caches"]))
    print("COMPLETE "+str(args.output/"report.json"),flush=True)


if __name__=="__main__":main()
