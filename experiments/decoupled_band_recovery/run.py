"""Offline queue for the isolated decoupled-value study; no automatic training."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys

from experiments.coherent_band_recovery.run import recipe as previous_recipe, SOURCES as PREVIOUS_SOURCES
from experiments.coherent_band_recovery.training import datasets,optimizer_groups
from utils.evaluation_progress import atomic_json,file_digest
from .loading import load_arm
from .operators import ARMS

ROOT=Path(__file__).resolve().parents[2]
NEW_SOURCES=tuple("experiments/decoupled_band_recovery/"+n for n in (
    "operators.py","model.py","loading.py","run.py","train.py"))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag",default="decoupled-band-v4-local-v1")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=["decoupled_local"])
    p.add_argument("--init-ckpt",type=Path,default=ROOT/"experiment_results/coherent_band_recovery/diagnose-local-paused-v1/inputs/phase7.ckpt")
    p.add_argument("--source-backbone",type=Path,help="Relocated original V2 checkpoint; SHA256 must match V3 provenance")
    p.add_argument("--train-root",type=Path,default=ROOT/"data_reduced/Train")
    p.add_argument("--lists-root",type=Path,default=ROOT/"data_reduced/lists")
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--samples-per-epoch",type=int,default=3072)
    p.add_argument("--patch-size",type=int,default=192)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--accumulate-grad-batches",type=int,default=8)
    p.add_argument("--num-workers",type=int,default=2)
    p.add_argument("--seed",type=int,default=20261201)
    p.add_argument("--lr",type=float,default=5e-6)
    p.add_argument("--new-module-lr",type=float,default=5e-5)
    p.add_argument("--row-chunk",type=int,default=8)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--preflight-only",action="store_true")
    return p


def recipe(args,arm):
    cfg=previous_recipe(args,arm)
    cfg.update(version=4,reference_kind="trained_V3_WITH_OLD_SPATIAL_INNOVATION_REMOVED",
        formulation="(A-A0)*Z + A*R" if arm.startswith("decoupled_") else "(A-A0)*(Z+R)" if arm=="coupled_local" else "no_new_correction",
        allocated_capacity_control="coupled_local/decoupled_shared/decoupled_local have identical parameter tensors",
        initialization="ALL arms equal V3-off, NOT native V3; old spatial operator removed, routing readout/value readouts zeroed")
    cfg["code_sha256"].update({n:file_digest(ROOT/n) for n in NEW_SOURCES})
    if args.source_backbone is not None:
        cfg["source_backbone"]=str(args.source_backbone.resolve(strict=True))
        cfg["source_backbone_sha256"]=file_digest(args.source_backbone)
    return cfg


def directories(cfg):
    return (ROOT/"experiment_results/decoupled_band_recovery"/cfg["tag"]/cfg["arm"],
            ROOT/"experiment_checkpoints"/(cfg["tag"]+"-"+cfg["arm"]))


def inspect_existing(cfg,resume):
    results,checkpoints=directories(cfg);path=results/"configuration.json"
    if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError(f"Changed configuration: {path}; use a fresh tag")
    if resume and (not path.is_file() or not (checkpoints/"last.ckpt").is_file()):raise RuntimeError("No resumable phase")
    if not resume and checkpoints.exists() and any(checkpoints.iterdir()):raise RuntimeError("Checkpoints exist; use --resume")
    if not path.exists() and results.exists() and any(results.iterdir()):raise RuntimeError("Unknown nonempty result directory")
    return path


def main():
    args=parser().parse_args()
    if len(set(args.arms))!=len(args.arms):raise ValueError("Duplicate arm")
    jobs=[]
    for arm in args.arms:
        cfg=recipe(args,arm);path=inspect_existing(cfg,args.resume)
        command=[sys.executable,"-u","-m","experiments.decoupled_band_recovery.train","--config",str(path)]
        if args.resume:command.append("--resume")
        jobs.append((cfg,path,command));print(shlex.join(command),flush=True)
    print(f"V4 common start = trained V3 WITHOUT old weak spatial correction (not native V3).\n"
          f"{args.epochs} NEW epochs/arm, batch{args.batch_size} x accumulation{args.accumulate_grad_batches}, "
          f"{args.samples_per_epoch//(args.batch_size*args.accumulate_grad_batches)} updates/epoch; patch{args.patch_size}.\n"
          f"ALL active backbone unfrozen; constant old LR{args.lr:g}/new LR{args.new_module_lr:g}; "
          "L1 only, five uniform tasks, sigma25 only. Fresh AdamW for every arm; phase resume retains AdamW.\n"
          "Full validation crops every epoch; best-macro + last; mechanism audits every5; no auto-stop or LR decay.",flush=True)
    if args.dry_run:return
    if args.preflight_only:
        import torch
        torch.set_num_threads(2)
        for cfg,_,_ in jobs:
            net,reference,meta=load_arm(cfg)
            _,report=optimizer_groups(net,cfg["base_lr"],cfg["new_lr"])
            print(json.dumps(dict(arm=cfg["arm"],source=meta,trainability=report),indent=2),flush=True)
            del net,reference
        for split,ds in zip(("train","validation"),datasets(jobs[0][0])):
            seen=set()
            for i,sample in enumerate(ds.base.sample_ids):
                if sample["de_type"] in seen:continue
                _,x,y=ds[(i,123)] if ds.training else ds[i]
                if x.shape!=y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():raise RuntimeError("Bad real pair")
                seen.add(sample["de_type"])
            print(f"CPU {split} five-task real-pair checks passed",flush=True)
        return
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/".decoupled_band_recovery.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,command in jobs:
            check_gpu_idle();inspect_existing(cfg,args.resume)
            if not path.exists():atomic_json(path,cfg)
            subprocess.run(command,cwd=ROOT,check=True)


if __name__=="__main__":main()
