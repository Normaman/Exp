"""Read-only follow-up: local references versus image-shared offset scores.

Also remove ONLY the new per-band nonlinear DW value corrections, retaining
identity values. These are inference sensitivities, not trained ablations.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import io
import json
import math
from pathlib import Path
import types

import torch
import torch.nn.functional as F

from .diagnose_trained import ROOT, OFFSETS, summarize
from .local_audit import state_digest
from .training import datasets, load_arm, identity
from experiments.frequency_interaction_audit import save_image, write_csv
from experiments.local_band_transfer_v2.diagnose import examples, image_metrics
from utils.evaluation_progress import atomic_json, file_digest


def mean_scores(self,state,guide):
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
    score=torch.cat(pieces,-2)
    # Average on the common FULL-support interior, not invalid border logits.
    interior=score[...,2:-2,2:-2] if min(h,w)>4 else score
    score=interior.mean((-2,-1),keepdim=True).expand_as(score)
    mask=torch.cat(masks,-2)
    bias=score.new_zeros((1,1,len(OFFSETS),1,1));bias[:,:,0]=math.log(len(OFFSETS)-1)
    prior=bias.expand(1,1,len(OFFSETS),h,w).masked_fill(~mask,-torch.inf).softmax(2)
    return (score+bias).masked_fill(~mask,-torch.inf).softmax(2),prior


@contextmanager
def probe(net,mode):
    if mode not in ("native","image_shared_scores","identity_values","shared_scores_identity_values"):
        raise ValueError(mode)
    resets=[];hooks=[]
    try:
        for level in (1,2,3):
            op=getattr(net.backbone,f"fre{level}").spatial
            if mode in ("image_shared_scores","shared_scores_identity_values"):
                exists="probabilities" in op.__dict__;old=op.__dict__.get("probabilities")
                def reset(op=op,e=exists,old=old):
                    if e:op.__dict__["probabilities"]=old
                    else:op.__dict__.pop("probabilities",None)
                resets.append(reset);op.probabilities=types.MethodType(mean_scores,op)
            if mode in ("identity_values","shared_scores_identity_values"):
                # Original V_b = Z_b + DW_b(GELU(Z_b)); suppress ONLY the DW term.
                for value in op.values:
                    hooks.append(value.register_forward_hook(lambda m,i,o:torch.zeros_like(o)))
        yield
    finally:
        for hook in hooks:hook.remove()
        for reset in reversed(resets):reset()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary",type=Path,default=ROOT/"experiment_results/coherent_band_recovery/diagnose-phase7-gpu-v1")
    p.add_argument("--ckpt",type=Path,default=ROOT/"experiment_results/coherent_band_recovery/diagnose-local-paused-v1/inputs/phase7.ckpt")
    p.add_argument("--config",type=Path,default=ROOT/"experiment_results/coherent_band_recovery/coherent-band-v3-local-v1/haar/configuration.json")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError("Use a fresh diagnostic output")
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    check_gpu_idle()
    torch.set_num_threads(2);torch.manual_seed(20261202)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True,warn_only=True)
    primary=json.loads((args.primary/"report.json").read_text())
    if primary["status"]!="complete":raise RuntimeError("Complete primary audit required")
    cfg=json.loads(args.config.read_text());digest=file_digest(args.ckpt)
    if digest!=primary["snapshot_sha256"]:raise RuntimeError("Checkpoint differs from primary audit")
    saved=torch.load(io.BytesIO(args.ckpt.read_bytes()),map_location="cpu",weights_only=False)
    if saved.get("coherent_recipe_sha256")!=identity(cfg):raise RuntimeError("Recipe mismatch")
    for name,expected in cfg["code_sha256"].items():
        if file_digest(ROOT/name)!=expected:raise RuntimeError("Training implementation changed")
    for name,expected in cfg["lists_sha256"].items():
        if file_digest(Path(cfg["lists_root"])/name)!=expected:raise RuntimeError("Data lists changed")
    net,source,_=load_arm(cfg)
    net.load_state_dict({k.removeprefix("net."):v for k,v in saved["state_dict"].items()},strict=True)
    del source,saved
    net.eval().requires_grad_(False);before=state_digest(net);net.cuda()
    _,val=datasets(cfg)
    base_rows=list(csv.DictReader((args.primary/"interventions.csv").open()))
    chosen=[r for r in base_rows if r["mode"]=="native" and r["scale"]=="all" and
            (r["task"] in ("denoise_25","derain"))]
    historical={m["image"]:(x,y,m["roi"]) for m,x,y in examples(ROOT.parent/"data/test")}
    args.output.mkdir(parents=True);rows=[]
    for index,record in enumerate(chosen):
        meta={k:record[k] for k in ("cohort","task","image")}
        if record["cohort"]=="validation_crop":
            _,x,y=val.base[int(record["dataset_index"])];x,y=x[None],y[None];roi=None
            meta["scene"]=record["scene"]
        else:x,y,roi=historical[record["image"]]
        x,y=x.cuda(),y.cuda()
        with torch.inference_mode():
            native=net(x).float()
            metrics0=image_metrics(x,y,native,native,roi)
            if abs(metrics0["psnr"]-float(record["psnr"]))>2e-4:raise RuntimeError("Native does not reproduce primary audit")
            for mode in ("native","image_shared_scores","identity_values","shared_scores_identity_values"):
                if mode=="native":output=native
                else:
                    with probe(net,mode):output=net(x).float()
                metrics=image_metrics(x,y,output,native,roi)
                row=dict(**meta,mode=mode,scale="all",**metrics)
                for key in ("psnr","keep_gradient_mse","flat_mse","roi_psnr","roi_gradient_mse"):
                    row["delta_"+key]=metrics[key]-metrics0[key] if metrics.get(key) is not None else None
                row["delta_vs_source_psnr"]=row["delta_psnr"]+float(record["delta_vs_source_psnr"])
                rows.append(row)
                if roi is not None:
                    x0,y0,x1,y1=roi
                    save_image(args.output/"images"/meta["image"]/(mode+"-roi.png"),output[...,y0:y1,x0:x1])
        write_csv(args.output/"interventions.csv",rows);write_csv(args.output/"summary.csv",summarize(rows))
        print(f"LOCALITY {index+1}/{len(chosen)} {meta['task']} {meta['image']}",flush=True)
    net.cpu()
    if state_digest(net)!=before or file_digest(args.ckpt)!=digest:raise RuntimeError("Unexpected state/checkpoint mutation")
    atomic_json(args.output/"report.json",dict(status="complete",phase_epoch=primary["phase_epoch"],checkpoint_sha256=digest,
        samples=len(chosen),forward_passes=len(rows),optimizer_steps=0,model_state_unchanged=True,checkpoint_unchanged=True,
        summary=summarize(rows),diagnostic_source_sha256=file_digest(__file__),
        limitations=["Inference interventions, not trained ablations or full test benchmarks",
                     "Image-shared scores retain image dependence, remove within-image learned score variation",
                     "Identity values remove only new nonlinear band-specific DW corrections",
                     "Native outputs reproduced the primary audit before evaluating interventions"]))


if __name__=="__main__":main()
