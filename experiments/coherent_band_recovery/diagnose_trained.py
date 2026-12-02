"""Read-only trained-V3 audit; never optimizes or edits training code/weights.

Shuffles RAW LEARNED SCORES before adding the destination prior/mask. Moving
post-softmax weights would also move the boundary-dependent fixed prior and
can manufacture a large perturbation even at the exactly neutral init.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

from .local_audit import load_source, state_digest
from .operators import BandSpatialRecovery, OFFSETS
from .training import build_arm, datasets, identity
from experiments.frequency_interaction_audit import select_indices, save_image, write_csv
from experiments.local_band_transfer_v2.diagnose import examples, image_metrics
from utils.dataset_utils import TASK_NAMES, validation_group_key
from utils.evaluation_progress import atomic_json, file_digest

ROOT=Path(__file__).resolve().parents[2]
LEVELS=(1,2,3)
MODES=("native","fixed_weights","no_condition","shuffle_condition","shuffle_scores")


def shuffled_scores(self,state,guide):
    """Keep destination boundary support/prior fixed; zero logits stay neutral."""
    b,d,h,w=state.shape
    sp=F.pad(state,(2,)*4,mode="replicate");gp=F.pad(guide,(2,)*4,mode="replicate")
    valid=F.pad(state.new_ones((1,1,h,w)),(2,)*4)
    pieces=[];masks=[]
    for start in range(0,h,self.row_chunk):
        stop=min(h,start+self.row_chunk)
        sn=self._neighbors(sp,start,stop,w);gn=self._neighbors(gp,start,stop,w)
        st=state[...,start:stop,:].unsqueeze(1).expand_as(sn)
        gt=guide[...,start:stop,:].unsqueeze(1).expand_as(gn)
        pair=torch.cat((st,sn,(st-sn).abs(),gt,gn,(gt-gn).abs()),2)
        score=self.score(pair.reshape(b*len(OFFSETS),6*d,stop-start,w))
        pieces.append(score.reshape(b,len(OFFSETS),self.heads,stop-start,w).transpose(1,2).float())
        masks.append(self._neighbors(valid,start,stop,w)[:,:,0].unsqueeze(1)>0)
    score=torch.cat(pieces,-2).roll((max(1,h//2),max(1,w//2)),(-2,-1))
    mask=torch.cat(masks,-2)
    bias=score.new_zeros((1,1,len(OFFSETS),1,1));bias[:,:,0]=math.log(len(OFFSETS)-1)
    prior=bias.expand(1,1,len(OFFSETS),h,w).masked_fill(~mask,-torch.inf).softmax(2)
    return (score+bias).masked_fill(~mask,-torch.inf).softmax(2),prior


@contextmanager
def operation(model,mode,levels=LEVELS):
    if mode not in MODES:raise ValueError(mode)
    restore=[]
    try:
        for level in LEVELS:
            op=getattr(model.backbone,f"fre{level}").spatial
            old_audit=op.audit
            restore.append(lambda op=op,a=old_audit:setattr(op,"audit",a))
            op.audit=mode if level in levels and mode!="shuffle_scores" else "native"
            if mode=="shuffle_scores" and level in levels:
                existed="probabilities" in op.__dict__;previous=op.__dict__.get("probabilities")
                def reset(op=op,existed=existed,previous=previous):
                    if existed:op.__dict__["probabilities"]=previous
                    else:op.__dict__.pop("probabilities",None)
                restore.append(reset)
                op.probabilities=types.MethodType(shuffled_scores,op)
        yield
    finally:
        for reset in reversed(restore):reset()


@contextmanager
def capture(model):
    records={};restore=[];hooks=[]
    try:
        for level in LEVELS:
            op=getattr(model.backbone,f"fre{level}").spatial
            existed="probabilities" in op.__dict__;previous=op.__dict__.get("probabilities")
            original=op.probabilities
            def reset(op=op,e=existed,p=previous):
                if e:op.__dict__["probabilities"]=p
                else:op.__dict__.pop("probabilities",None)
            restore.append(reset)
            def inspect(self,state,guide,original=original,level=level):
                p,p0=original(state,guide);delta=p-p0
                interior=delta[...,2:-2,2:-2] if min(delta.shape[-2:])>4 else delta
                records[level]=dict(probability_change_rms=float(delta.square().mean().sqrt()),
                    learned_spatial_variation_rms=float((interior-interior.mean((-2,-1),keepdim=True)).square().mean().sqrt()),
                    learned_offset_bias_rms=float(interior.mean((-2,-1)).square().mean().sqrt()),
                    center_mass=float(p[:,:,0].mean()),fixed_prior_center_mass=float(p0[:,:,0].mean()),
                    probability_spatial_std=float(p.std((-2,-1),unbiased=False).mean()),
                    fixed_prior_spatial_std=float(p0.std((-2,-1),unbiased=False).mean()))
                return p,p0
            op.probabilities=types.MethodType(inspect,op)
            def feature(m,inputs,output,level=level):
                state_rms=float(inputs[0].float().square().mean().sqrt())
                update_rms=float(output.float().square().mean().sqrt())
                records[level].update(state_rms=state_rms,innovation_rms=update_rms,
                    innovation_state_ratio=update_rms/max(state_rms,1e-12))
            hooks.append(op.register_forward_hook(feature))
        yield records
    finally:
        for hook in hooks:hook.remove()
        for reset in reversed(restore):reset()


def neutral_shuffle_check():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        op=BandSpatialRecovery(8).eval();x=torch.randn(1,8,32,32);g=torch.randn_like(x)
        with torch.no_grad():
            native=op(x,g)
            op.audit="shuffle_weights";old=op(x,g)
            op.audit="native";op.probabilities=types.MethodType(shuffled_scores,op)
            corrected=op(x,g)
        if torch.count_nonzero(native) or torch.count_nonzero(corrected):
            raise RuntimeError("Corrected neutral shuffle test failed")
        return dict(native_rms=float(native.square().mean().sqrt()),
                    old_shuffled_weights_rms=float(old.square().mean().sqrt()),
                    corrected_shuffled_scores_rms=float(corrected.square().mean().sqrt()))


def drift(initial,trained):
    grouped=defaultdict(lambda:dict(count=0,delta_square=0.,initial_square=0.))
    initial_state=initial.state_dict()
    for name,value in trained.state_dict().items():
        if not value.is_floating_point():continue
        first=initial_state[name]
        if ".spatial." in name:
            group="new_"+name.split(".spatial.")[1].split(".")[0]
        elif ".fre" in name:group="base_frequency"
        elif any(s in name for s in ("encoder_level","patch_embed","down")):group="encoder"
        elif "latent." in name:group="latent"
        else:group="decoder"
        row=grouped[group];row["count"]+=value.numel()
        row["delta_square"]+=float((value.double()-first.double()).square().sum())
        row["initial_square"]+=float(first.double().square().sum())
    return {k:dict(parameters=v["count"],update_rms=(v["delta_square"]/v["count"])**.5,
        initial_rms=(v["initial_square"]/v["count"])**.5,
        relative_l2=(v["delta_square"]/v["initial_square"])**.5 if v["initial_square"] else None) for k,v in grouped.items()}


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:groups[row["cohort"],row["task"],row["mode"],row["scale"]].append(row)
    result=[]
    for (cohort,task,mode,scale),records in groups.items():
        item=dict(cohort=cohort,task=task,mode=mode,scale=scale,images=len(records),
                  scenes=len({r.get("scene",r["image"]) for r in records}))
        for metric in ("psnr","delta_psnr","delta_vs_source_psnr","keep_gradient_mse","delta_keep_gradient_mse",
                       "flat_mse","delta_flat_mse","roi_psnr","delta_roi_psnr","clipped_output_change_rms"):
            values=[r[metric] for r in records if r.get(metric) is not None]
            item[metric]=float(np.mean(values)) if values else None
        result.append(item)
    return result


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=ROOT/"experiment_results/coherent_band_recovery/coherent-band-v3-local-v1/haar/configuration.json")
    p.add_argument("--ckpt",type=Path,default=ROOT/"experiment_checkpoints/coherent-band-v3-local-v1-haar/last.ckpt")
    p.add_argument("--test-root",type=Path,default=ROOT.parent/"data/test")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--focus-per-task",type=int,default=12)
    p.add_argument("--other-per-task",type=int,default=4)
    p.add_argument("--scale-per-task",type=int,default=2)
    p.add_argument("--skip-examples",action="store_true")
    return p


def main():
    args=parser().parse_args()
    if args.output.exists():raise FileExistsError("Use a new diagnostic output; never overwrite earlier evidence")
    if min(args.focus_per_task,args.other_per_task)<1 or args.scale_per_task<0:raise ValueError("Invalid bounded budget")
    if args.device=="cuda":
        from experiments.local_band_transfer_v2.run import check_gpu_idle
        check_gpu_idle()
    torch.set_num_threads(2);torch.manual_seed(20261202)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    cfg=json.loads(args.config.read_text())
    if cfg["arm"] not in ("haar","polyphase"):raise ValueError("Requires a trained V3 arm")
    blob=args.ckpt.read_bytes();snapshot_sha=hashlib.sha256(blob).hexdigest()
    saved=torch.load(io.BytesIO(blob),map_location="cpu",weights_only=False);del blob
    if saved.get("coherent_recipe_sha256")!=identity(cfg):raise RuntimeError("Checkpoint/config mismatch")
    if file_digest(cfg["init_ckpt"])!=cfg["source_sha256"]:raise RuntimeError("Source checkpoint changed")
    for name,expected in cfg["code_sha256"].items():
        if file_digest(ROOT/name)!=expected:raise RuntimeError(f"Training implementation changed: {name}")
    for name,expected in cfg["lists_sha256"].items():
        if file_digest(Path(cfg["lists_root"])/name)!=expected:raise RuntimeError("Dataset lists changed")
    source,_=load_source(Path(cfg["init_ckpt"]))
    torch.manual_seed(cfg["seed"])
    net=build_arm(source,cfg["arm"],cfg["row_chunk"])
    initial=build_arm(source,cfg["arm"],cfg["row_chunk"])
    # Use EXACT student initial new-operator tensors for drift, not a second RNG draw.
    initial.load_state_dict(net.state_dict())
    net.load_state_dict({k.removeprefix("net."):v for k,v in saved["state_dict"].items()},strict=True)
    report=dict(status="running",config=str(args.config.resolve()),checkpoint=str(args.ckpt.resolve()),
        snapshot_sha256=snapshot_sha,phase_epoch=int(saved["epoch"])+1,global_step=int(saved["global_step"]),
        source_sha256=cfg["source_sha256"],device=args.device,optimizer_steps=0,
        neutral_shuffle_check=neutral_shuffle_check(),parameter_drift=drift(initial,net),
        limitations=["Small exploratory validation cohort, not full test metrics or trained ablations",
                     "Fixed GT masks are structure/residual proxies, not semantic clean/rain labels",
                     "Images24/74 are illustrations, not checkpoint-selection samples",
                     "Spatial interventions can be out of distribution; sensitivity does not prove useful learning",
                     "Raw learned-score shuffle preserves destination fixed priors and valid supports",
                     "Checkpoint pinned in memory; no parameter/optimizer updates or training-code edits"])
    del saved,initial;gc.collect()
    net.eval().requires_grad_(False);source.eval().requires_grad_(False)
    before_net,before_source=state_digest(net),state_digest(source)
    _,val=datasets(cfg)
    samples=[]
    for task in (1,3,4,5,6):
        maximum=args.focus_per_task if task in (1,3) else args.other_per_task
        seen=set()
        for index in select_indices(val.base.sample_ids,[task],0,6132026):
            record=val.base.sample_ids[index];scene=validation_group_key(record)
            if scene in seen:continue
            _,x,y=val.base[index]
            samples.append((dict(cohort="validation_crop",task=TASK_NAMES[task],image=str(record["clean_id"]),
                                 scene=scene,dataset_index=index),x[None],y[None]))
            seen.add(scene)
            if len(seen)>=maximum:break
    if not args.skip_examples:samples.extend(examples(args.test_root))
    args.output.mkdir(parents=True)
    atomic_json(args.output/"report.json",report)
    source.to(args.device);net.to(args.device)
    rows=[];features=[];task_counts=defaultdict(int);started=time.monotonic()
    for index,(meta,x,y) in enumerate(samples):
        x,y=x.to(args.device),y.to(args.device)
        with torch.inference_mode():
            original=source(x).float()
            with operation(net,"native"),capture(net) as stats:native=net(x).float()
            baseline=image_metrics(x,y,native,native,meta.get("roi"))
            source_metrics=image_metrics(x,y,original,native,meta.get("roi"))
            plans=[(mode,LEVELS) for mode in MODES]
            if meta["cohort"]=="historical_test_illustration" or (
                    meta["task"] in ("denoise_25","derain") and task_counts[meta["task"]]<args.scale_per_task):
                plans.extend(("fixed_weights",(level,)) for level in LEVELS)
            results=[("source_v2",LEVELS,original,source_metrics)]
            for mode,levels in plans:
                if mode=="native":output=native
                else:
                    with operation(net,mode,levels):output=net(x).float()
                results.append((mode,levels,output,image_metrics(x,y,output,native,meta.get("roi"))))
            for mode,levels,output,metrics in results:
                row=dict(**meta,mode=mode,scale="all" if levels==LEVELS else "fre"+str(levels[0]),**metrics)
                row["delta_vs_source_psnr"]=metrics["psnr"]-source_metrics["psnr"]
                for key in ("psnr","keep_gradient_mse","flat_mse","roi_psnr","roi_gradient_mse"):
                    row["delta_"+key]=metrics[key]-baseline[key] if metrics.get(key) is not None else None
                rows.append(row)
                if meta["cohort"]=="historical_test_illustration":
                    folder=args.output/"images"/meta["image"]
                    label=mode+"-"+row["scale"]
                    save_image(folder/(label+".png"),output)
                    x0,y0,x1,y1=meta["roi"]
                    save_image(folder/(label+"-roi.png"),output[...,y0:y1,x0:x1])
            features.extend(dict(**meta,scale="fre"+str(level),**values) for level,values in stats.items())
            if meta["cohort"]=="historical_test_illustration":
                save_image(args.output/"images"/meta["image"]/"input.png",x)
                save_image(args.output/"images"/meta["image"]/"GT.png",y)
        task_counts[meta["task"]]+=1
        write_csv(args.output/"interventions.csv",rows);write_csv(args.output/"features.csv",features)
        write_csv(args.output/"summary.csv",summarize(rows))
        atomic_json(args.output/"progress.json",dict(processed=index+1,total=len(samples),elapsed_seconds=time.monotonic()-started))
        print(f"AUDIT {index+1}/{len(samples)} {meta['task']} {meta['image']}: "
              f"PSNR={baseline['psnr']:.5f}; delta_vs_source={baseline['psnr']-source_metrics['psnr']:+.5f}; "
              f"elapsed={time.monotonic()-started:.1f}s",flush=True)
    net.cpu();source.cpu()
    if state_digest(net)!=before_net or state_digest(source)!=before_source:raise RuntimeError("Unexpected model-state mutation")
    report.update(status="complete",samples=len(samples),forward_passes=len(rows),
        elapsed_seconds=time.monotonic()-started,model_states_unchanged=True,
        checkpoint_path_changed_during_audit=file_digest(args.ckpt)!=snapshot_sha,
        summary=summarize(rows),diagnostic_source_sha256=file_digest(__file__))
    atomic_json(args.output/"report.json",report)
    print(json.dumps(dict(status="complete",output=str(args.output),phase_epoch=report["phase_epoch"])),flush=True)


if __name__=="__main__":main()
