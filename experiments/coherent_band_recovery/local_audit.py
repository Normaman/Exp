"""Bounded real-checkpoint migration audit; no optimizer or training updates.

FP32 migration metrics and BF16 forward/backward timings are separate tests.
The prototype must match V2 with messages zero, NOT V2's native function.
Historical test images are illustrations only; do not select models on them.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .model import AdaIR
from experiments.local_band_transfer_v2.diagnose import (
    examples, image_metrics, intervention, make_dataset,
)
from experiments.frequency_interaction_audit import select_indices, save_image, write_csv
from utils.evaluation_progress import atomic_json, file_digest

ROOT = Path(__file__).resolve().parents[2]


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_source(path):
    from utils.model_factory import build_model
    saved = torch.load(path, map_location="cpu", weights_only=False)
    variant = saved["hyper_parameters"]["model_variant"]
    if variant != "cart_ablation_fre_replace_v2_proposal":
        raise ValueError("Requires an actual V2 proposal checkpoint, not V1 or official AdaIR")
    source = build_model(variant, decoder=True).eval()
    source.load_state_dict({k.removeprefix("net."): v for k, v in saved["state_dict"].items()}, strict=True)
    return source, dict(epoch=int(saved["epoch"])+1, global_step=int(saved["global_step"]))


def benchmark(model, image, target, device, repeats):
    """All active model parameters may receive gradients; never applies them."""
    before = state_digest(model)
    model.requires_grad_(True).eval()
    image, target = image.to(device), target.to(device)
    runs = []
    for index in range(repeats+1):
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            output = model(image)
            loss = (output.float()-target).abs().mean()
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter()-started
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not torch.isfinite(loss) or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError("Nonfinite loss or gradient in bounded backward")
        score_norms = {}
        if isinstance(model, AdaIR):
            score_norms = {f"fre{level}": float(getattr(model.backbone, f"fre{level}").spatial.score[-1].weight.grad.float().norm())
                           for level in (1,2,3)}
            if not all(v > 0 for v in score_norms.values()):
                raise RuntimeError("A new scale has a dead first-backward score head")
        if index:
            runs.append(dict(seconds=elapsed, l1=float(loss.detach()), score_head_grad_norm=score_norms,
                peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None,
                peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type=="cuda" else None))
        del output, loss, grads
    model.zero_grad(set_to_none=True)
    if state_digest(model) != before:
        raise RuntimeError("Unexpected parameter/buffer mutation; benchmark must never update weights")
    return dict(batch_size=image.shape[0], patch=list(image.shape[-2:]), precision="BF16_autocast_FP32_L1",
        warmup_passes=1, measured_passes=repeats, mean_forward_backward_seconds=float(np.mean([r["seconds"] for r in runs])),
        runs=runs, optimizer_steps=0, state_unchanged=True,
        limitation="No optimizer/loader/validation/checkpoint time; not a training epoch ETA")


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=ROOT/"ckpt/best-macro-060-0.0269.ckpt")
    p.add_argument("--manifest", type=Path, default=ROOT/"experiment_results/fre_replace_v2/diagnose-epoch61-20261201/contribution/manifest.json")
    p.add_argument("--train-root", type=Path, default=ROOT/"data_reduced/Train")
    p.add_argument("--lists-root", type=Path, default=ROOT/"data_reduced/lists")
    p.add_argument("--test-root", type=Path, default=ROOT.parent/"data/test")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--per-task", type=int, default=2)
    p.add_argument("--row-chunk", type=int, default=8)
    p.add_argument("--benchmark-repeats", type=int, default=2)
    p.add_argument("--skip-examples", action="store_true")
    return p


def main():
    args=parser().parse_args()
    if min(args.per_task,args.row_chunk,args.benchmark_repeats)<1:
        raise ValueError("Use positive bounded budgets")
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory; never overwrite earlier evidence")
    device=torch.device(args.device)
    if device.type=="cuda" and (not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<3500*2**20):
        raise RuntimeError("CUDA unavailable or less than 3.5 GiB free; no processes were stopped")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.manual_seed(20261202); random.seed(20261202); np.random.seed(20261202)
    old=json.loads(args.manifest.read_text())
    digest=file_digest(args.ckpt)
    if digest!=old["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint differs from the pinned server diagnosis; supply its matching manifest")
    source,meta=load_source(args.ckpt)
    before=state_digest(source)
    recipe=dict(old["recipe"],train_root=str(args.train_root.resolve()),lists_root=str(args.lists_root.resolve()))
    for relative,expected in recipe["lists_sha256"].items():
        if file_digest(args.lists_root/relative)!=expected:
            raise RuntimeError(f"Dataset list changed: {relative}")
    dataset=make_dataset(recipe,"validation")
    from utils.dataset_utils import TASK_NAMES, validation_group_key
    samples=[]
    for index in select_indices(dataset.sample_ids,[1,3,4,5,6],args.per_task,old["sample_seed"]):
        _,x,y=dataset[index]
        record=dataset.sample_ids[index]
        samples.append((dict(cohort="validation_crop",task=TASK_NAMES[record["de_type"]],
                             image=str(record["clean_id"]),dataset_index=index,
                             scene=validation_group_key(record)),x[None],y[None]))
    if not args.skip_examples:
        samples.extend(examples(args.test_root))
    args.output.mkdir(parents=True)
    report=dict(status="running",checkpoint=str(args.ckpt.resolve()),checkpoint_sha256=digest,**meta,
        device=str(device),gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,
        samples=[s[0] for s in samples],recipe=recipe,optimizer_steps=0,quality_improvement_claim=False,
        migration_precision="FP32_no_TF32",benchmarks={},
        limitations=["Untrained new path: validates migration and nonzero first gradient, not learned usefulness",
                     "Small validation crops are not full test-set results",
                     "Images24/74 are historical illustrations, not model-selection samples",
                     "Local paths and list hashes checked; full dataset pixel inventory not rehashed"])
    atomic_json(args.output/"report.json",report)
    cache={}; rows=[]

    def evaluate(name,net,mode=None):
        net.to(device).eval()
        for index,(sample,x,y) in enumerate(samples):
            x,y=x.to(device),y.to(device)
            with torch.inference_mode():
                if mode:
                    with intervention(net,mode): output=net(x).float()
                else:
                    output=net(x).float()
                if not torch.isfinite(output).all(): raise RuntimeError("Nonfinite migration output")
                if name=="v2_native": cache[index]={"native":output.cpu()}
                if name=="v2_zero_messages": cache[index]["zero"]=output.cpu()
                native=cache[index]["native"].to(device)
                metrics=image_metrics(x,y,output,native,sample.get("roi"))
                row=dict(**sample,arm=name,**metrics)
                if name.startswith("v3_"):
                    gap=float((output-cache[index]["zero"].to(device)).abs().max())
                    row["max_abs_gap_vs_v2_zero_messages"]=gap
                    if gap>2e-5: raise RuntimeError(f"Migration no longer neutral: {name}: {gap}")
                rows.append(row)
                if sample["cohort"]=="historical_test_illustration":
                    folder=args.output/"images"/sample["image"]
                    save_image(folder/(name+".png"),output)
                    x0,y0,x1,y1=sample["roi"]
                    save_image(folder/(name+"-roi.png"),output[...,y0:y1,x0:x1])
                    if name=="v2_native":
                        save_image(folder/"input.png",x);save_image(folder/"target.png",y)
            print(f"{name} {index+1}/{len(samples)} {sample['task']} {sample['image']}: {metrics['psnr']:.5f}",flush=True)
            write_csv(args.output/"migration.csv",rows)

    evaluate("v2_native",source)
    evaluate("v2_zero_messages",source,"zero_messages")
    first=next(s for s in samples if s[0]["task"]=="denoise_25")
    print("V2 BF16 forward/backward resource check (no updates)",flush=True)
    report["benchmarks"]["v2_native"]=benchmark(source,first[1],first[2],device,args.benchmark_repeats)
    source.cpu();gc.collect()
    if device.type=="cuda":torch.cuda.empty_cache()
    for basis in ("polyphase","haar"):
        torch.manual_seed(20261202)
        net=AdaIR(source,basis=basis,row_chunk=args.row_chunk).eval()
        evaluate("v3_"+basis,net)
        print(f"V3 {basis} BF16 forward/backward resource check (no updates)",flush=True)
        report["benchmarks"]["v3_"+basis]=benchmark(net,first[1],first[2],device,args.benchmark_repeats)
        net.cpu();del net;gc.collect()
        if device.type=="cuda":torch.cuda.empty_cache()
        atomic_json(args.output/"report.json",report)
    base={(r["cohort"],r["task"],r["image"]):r for r in rows if r["arm"]=="v2_native"}
    grouped=defaultdict(list)
    for row in rows:
        reference=base[row["cohort"],row["task"],row["image"]]
        row["delta_psnr"]=row["psnr"]-reference["psnr"]
        grouped[row["cohort"],row["task"],row["arm"]].append(row)
    summaries=[dict(cohort=c,task=t,arm=a,count=len(records),
                    psnr=float(np.mean([r["psnr"] for r in records])),
                    delta_psnr=float(np.mean([r["delta_psnr"] for r in records])))
               for (c,t,a),records in grouped.items()]
    write_csv(args.output/"migration.csv",rows)
    write_csv(args.output/"summary.csv",summaries)
    if state_digest(source)!=before or file_digest(args.ckpt)!=digest:
        raise RuntimeError("Source state/checkpoint unexpectedly mutated")
    report.update(status="complete",source_state_unchanged=True,checkpoint_unchanged=True,summary=summaries)
    atomic_json(args.output/"report.json",report)
    print(json.dumps(dict(status="complete",output=str(args.output),benchmarks=report["benchmarks"]),indent=2))


if __name__=="__main__":main()
