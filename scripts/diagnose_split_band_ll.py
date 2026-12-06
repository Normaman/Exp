"""Read-only fixed-validation LL writeback diagnosis; no optimizer/model writes.

Kept OUTSIDE the hashed training package so preparing this diagnostic does not
change the running experiment's immutable recipe. Prefix reuse is checked
against ordinary complete forwards before processing the validation inventory.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from experiments.split_band_recovery.model import AdaIR
from experiments.coherent_band_recovery.training import datasets, identity
from experiments.cross_band_kernel.run import verify_recipe
from train_experiment import batch_ssim
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest

CASES = {"native": (), "no_ll_all": (1,2,3), "no_ll_fre1": (1,),
         "no_ll_fre2": (2,), "no_ll_fre3": (3,)}


@torch.inference_mode()
def cached_predictions(net, image):
    """Exact shared-prefix DAG for the current AFEM carrier, eval only."""
    if net.training:
        raise ValueError("Prefix reuse is inference-only")
    def fre(level, value, off=False):
        net.set_intervention("no_ll_intra" if off else "native", (level,))
        return getattr(net, f"fre{level}")(image, value)
    def stage3(value, e3):
        return net._stage(net.decoder_level3,
            net.reduce_chan_level3(torch.cat((net.up4_3(value), e3), 1)))
    def stage2(value, e2):
        return net._stage(net.decoder_level2,
            net.reduce_chan_level2(torch.cat((net.up3_2(value), e2), 1)))
    def tail(value, e1):
        decoded = net._stage(net.decoder_level1, torch.cat((net.up2_1(value), e1), 1))
        return net.output(net._stage(net.refinement, decoded))+image
    try:
        net.set_intervention("native")
        e1 = net._stage(net.encoder_level1, net.patch_embed(image))
        e2 = net._stage(net.encoder_level2, net.down1_2(e1))
        e3 = net._stage(net.encoder_level3, net.down2_3(e2))
        latent = net.bottleneck_enhancer(net._stage(net.latent, net.down3_4(e3)))
        before2 = stage3(fre(1, latent), e3)
        before3 = stage2(fre(2, before2), e2)
        native = tail(fre(3, before3), e1)
        no3 = tail(fre(3, before3, True), e1)
        no2 = tail(fre(3, stage2(fre(2, before2, True), e2)), e1)
        # Both fre1-only and all-off share the same changed Fre1 and decoder3.
        changed2 = stage3(fre(1, latent, True), e3)
        no1 = tail(fre(3, stage2(fre(2, changed2), e2)), e1)
        no_all = tail(fre(3, stage2(fre(2, changed2, True), e2), True), e1)
        return dict(native=native, no_ll_all=no_all, no_ll_fre1=no1, no_ll_fre2=no2, no_ll_fre3=no3)
    finally:
        net.set_intervention("native")


def derivatives(image):
    gray = image.float().mean(1,keepdim=True)
    kernel = image.new_tensor([[[-1.,0,1],[-2,0,2],[-1,0,1]],
                               [[-1.,-2,-1],[0,0,0],[1,2,1]]])[:,None]/8
    return F.conv2d(F.pad(gray,(1,1,1,1),mode="replicate"),kernel)


def masks(image, target):
    clean_grad = derivatives(target)
    strength = clean_grad.square().sum(1,keepdim=True).sqrt()
    edge = strength >= strength.quantile(.7)
    mismatch = (derivatives(image)-clean_grad).abs().mean(1,keepdim=True)
    keep = edge & (mismatch <= mismatch[edge].median())
    affected = (image-target).abs().mean(1,keepdim=True)
    return dict(keep=keep, flat=strength <= strength.quantile(.3),
                affected=affected >= affected.quantile(.7)), clean_grad


def metric_row(output, target, region, clean_grad):
    if not torch.isfinite(output).all():
        raise RuntimeError("Nonfinite UNCLAMPED output")
    pred = output.float().clamp(0,1)
    error = (pred-target.float()).square().mean(1,keepdim=True)
    grad_error = (derivatives(pred)-clean_grad).abs().mean(1,keepdim=True)
    def masked(value, mask):
        return float(value[mask].mean()) if mask.any() else None
    return dict(psnr=float(-10*error.mean().clamp_min(1e-12).log10()),
        ssim=float(batch_ssim(pred,target.float())[0]),
        keep_gradient_mae=masked(grad_error,region["keep"]),
        affected_pixel_mse=masked(error,region["affected"]),
        flat_pixel_mse=masked(error,region["flat"]))


def aggregate(rows):
    result = {}
    for task in sorted({r["task"] for r in rows}):
        selected = [r for r in rows if r["task"]==task]
        result[task] = {}
        for case in CASES:
            values = [r["cases"][case] for r in selected]
            item = {key:statistics.mean(v[key] for v in values if v[key] is not None)
                    for key in values[0] if any(v[key] is not None for v in values)}
            changes = [r["cases"][case]["psnr"]-r["cases"]["native"]["psnr"] for r in selected]
            item.update(count=len(values), delta_psnr=statistics.mean(changes),
                median_delta_psnr=statistics.median(changes), positive_count=sum(x>0 for x in changes),
                min_delta_psnr=min(changes),max_delta_psnr=max(changes))
            source = [r["source_reference"] for r in selected if r["source_reference"] is not None]
            if len(source)==len(selected):
                item.update(source_psnr=statistics.mean(v["psnr"] for v in source),
                            source_ssim=statistics.mean(v["ssim"] for v in source))
                item["delta_source_psnr"] = item["psnr"]-item["source_psnr"]
            result[task][case] = item
    return result


def load_references(directory, cfg):
    """Read metric cache only; never alter the training cache."""
    records = {}
    for path in directory.glob("reference-*.json"):
        saved = json.loads(path.read_text())
        p = saved["protocol"]
        if (p.get("source_sha256") != cfg["source_sha256"] or p.get("seed") != cfg["seed"]
                or p.get("patch") != cfg["patch_size"] or p.get("lists_sha256") != cfg["lists_sha256"]
                or p.get("train_root") != cfg["train_root"] or p.get("code_sha256") != cfg["code_sha256"]):
            continue
        if (saved.get("version") != 1 or
                saved.get("fingerprint") != hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()):
            raise RuntimeError("Invalid reference cache fingerprint")
        for key, value in saved["records"].items():
            if not all(math.isfinite(value[k]) for k in ("psnr","ssim")):
                raise RuntimeError("Nonfinite reference cache")
            if key in records and records[key]!=value:
                raise RuntimeError("Conflicting cached source metrics")
            records[key] = value
    return records


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(args.threads)
    if args.threads < 1:
        raise ValueError("Positive CPU threads required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True,warn_only=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        from experiments.local_band_transfer_v2.run import check_gpu_idle
        check_gpu_idle()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
    # Read once from an open file: training may atomically replace/delete its
    # best path later. The loaded snapshot and digest remain fixed throughout.
    with args.ckpt.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
        stream.seek(0)
        saved = torch.load(stream,map_location="cpu",weights_only=False)
    cfg = saved["hyper_parameters"]["cfg"]
    if cfg.get("study") != "split_band_recovery" or cfg["arm"] != "joint":
        raise RuntimeError("This diagnosis requires a native split-band joint checkpoint")
    verify_recipe(cfg)
    if saved.get("split_band_recipe_sha256") != identity(cfg):
        raise RuntimeError("Checkpoint recipe mismatch")
    torch.manual_seed(cfg["seed"])
    net = AdaIR(configuration="split_band_recovery_joint").eval().requires_grad_(False)
    net.load_state_dict({k.removeprefix("net."):v for k,v in saved["state_dict"].items()},strict=True)
    net.to(device)
    epoch = int(saved["epoch"])+1
    step = int(saved["global_step"])
    del saved
    _, val = datasets(cfg)
    expected_counts = defaultdict(int)
    for item in val.base.sample_ids:
        expected_counts[TASK_NAMES[item["de_type"]]] += 1
    history_path = ROOT/"experiment_results/split_band_recovery"/cfg["tag"]/cfg["arm"]/"history.json"
    training_row = next(r for r in json.loads(history_path.read_text()) if r["phase_epoch"]==epoch)
    references = load_references(history_path.parent.parent/"reference_cache",cfg)
    counts, rows = defaultdict(int), []
    started = time.monotonic()
    parity = {}
    for index in range(len(val)):
        metadata,image,target = val[index]
        task,content = int(metadata[1]),metadata[2]
        task_name = TASK_NAMES[task]
        if args.per_task and counts[task_name]>=args.per_task:
            continue
        image,target = image[None].float().to(device),target[None].float().to(device)
        t0 = time.monotonic()
        predictions = cached_predictions(net,image)
        if not rows:
            for case,levels in CASES.items():
                try:
                    net.set_intervention("no_ll_intra" if levels else "native",levels or (1,2,3))
                    full = net(image)
                finally:
                    net.set_intervention("native")
                error = float((full-predictions[case]).abs().max())
                parity[case] = error
                if error > 1e-6:
                    raise RuntimeError("Cached prefix changes inference: "+str(parity))
            print("PREFIX PARITY "+json.dumps(parity),flush=True)
        region,clean_grad = masks(image,target)
        metrics = {case:metric_row(value,target,region,clean_grad) for case,value in predictions.items()}
        reference = references.get(f"{task}:{content}")
        if reference is None:
            raise RuntimeError("Missing exact-content cached AFEM reference; refusing silent baseline mismatch")
        native = predictions["native"].clamp(0,1)
        row = dict(index=index,task=task_name,image=str(metadata[0]),content_identity=content,
            source_reference=reference,cases=metrics,output_change_rms={case:float((value.clamp(0,1)-native).square().mean().sqrt())
                for case,value in predictions.items()},elapsed_seconds=time.monotonic()-t0)
        rows.append(row)
        counts[task_name] += 1
        if len(rows)%10==0 or args.per_task:
            report = dict(status="running",kind="read-only fixed-validation inference, NOT public test",epoch=epoch,
                checkpoint_sha256=digest.hexdigest(),processed=len(rows),expected_counts=dict(expected_counts),
                counts=dict(counts),elapsed_seconds=time.monotonic()-started,tasks=aggregate(rows),prefix_parity=parity)
            atomic_json(args.output.with_suffix(".progress.json"),report)
            print("PROGRESS "+json.dumps({k:report[k] for k in ("processed","counts","elapsed_seconds")}),flush=True)
    if not args.per_task and dict(counts)!=dict(expected_counts):
        raise RuntimeError("Incomplete validation inventory")
    summary = aggregate(rows)
    errors = {task:summary[task]["native"]["psnr"]-training_row["tasks"][task]["psnr"] for task in summary}
    if not args.per_task and any(abs(v)>.002 for v in errors.values()):
        raise RuntimeError("Native inference does not match saved training validation: "+str(errors))
    report = dict(status="complete",kind="full fixed-validation inference" if not args.per_task else "bounded timing smoke only",
        checkpoint=str(args.ckpt),checkpoint_sha256=digest.hexdigest(),epoch=epoch,global_step=step,
        recipe_sha256=identity(cfg),optimizer_updates=0,device=str(device),threads=args.threads,images=len(rows),
        counts=dict(counts),expected_counts=dict(expected_counts),cases=CASES,tasks=summary,
        macro_delta_native={case:statistics.mean(t[case]["delta_psnr"] for t in summary.values()) for case in CASES},
        native_vs_training_psnr=errors,prefix_parity=parity,elapsed_seconds=time.monotonic()-started,rows=rows,
        notes=["No optimizer or model writes; no training process stopped; FP32 inference, TF32 off.",
            "Source metrics are exact-content cached AFEM FP32 GPU validation values; all within-checkpoint interventions use the same device and precision.",
            "Keep/affected/flat masks are fixed paired-image diagnostic proxies, NOT semantic rain/texture labels.",
            "Post-hoc inference sensitivity does not prove a design defect or training-time improvement."])
    atomic_json(args.output,report)
    print("FINAL "+json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",choices=("cpu","cuda:0"),default="cpu")
    p.add_argument("--per-task",type=int,default=0,help="0=FULL validation; positive=bounded timing smoke")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.per_task < 0:
        raise ValueError("Nonnegative sample limit required")
    run(args)
