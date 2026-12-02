"""Explicit local offline queue. Dry-run/preflight never launches training."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

from .training import ARMS, datasets, load_arm
from utils.evaluation_progress import atomic_json, file_digest

ROOT=Path(__file__).resolve().parents[2]
SOURCES=("experiments/coherent_band_recovery/model.py","experiments/coherent_band_recovery/operators.py",
         "experiments/coherent_band_recovery/training.py","experiments/coherent_band_recovery/train.py",
         "experiments/coherent_band_recovery/run.py","experiments/coherent_band_recovery/local_audit.py",
         "experiments/local_band_transfer_v2/model.py","experiments/local_band_transfer_v2/operators.py",
         "experiments/local_band_transfer_v2/cached_validation.py","utils/dataset_utils.py",
         "utils/degradation_utils.py","utils/image_utils.py","train_experiment.py","utils/model_factory.py",
         "net/model_original.py","net/model_cart.py","net/model_frequency_expert_ablation.py")


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag",default="coherent-band-v3-local-v1")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=["haar"])
    p.add_argument("--init-ckpt",type=Path,default=ROOT/"ckpt/best-macro-060-0.0269.ckpt")
    p.add_argument("--train-root",type=Path,default=ROOT/"data_reduced/Train")
    p.add_argument("--lists-root",type=Path,default=ROOT/"data_reduced/lists")
    p.add_argument("--epochs",type=int,default=20,help="Additional epochs, phase starts at local epoch0; source epoch61 recorded separately")
    p.add_argument("--samples-per-epoch",type=int,default=3072)
    p.add_argument("--patch-size",type=int,default=192)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--accumulate-grad-batches",type=int,default=8)
    p.add_argument("--num-workers",type=int,default=2)
    p.add_argument("--seed",type=int,default=20261201)
    p.add_argument("--lr",type=float,default=5e-6,help="Constant LR for ALL pretrained active paths, including encoder")
    p.add_argument("--new-module-lr",type=float,default=5e-5,help="Constant LR for new spatial operator only; ignored by V2")
    p.add_argument("--row-chunk",type=int,default=8)
    p.add_argument("--resume",action="store_true",help="Resume this phase's last.ckpt incl. Adam; no phase-epoch reset")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--preflight-only",action="store_true",help="CPU model and real data-pair checks only")
    return p


def recipe(args,arm):
    if not args.tag or Path(args.tag).name!=args.tag or args.tag in (".",".."):
        raise ValueError("Use one safe directory name for --tag")
    if min(args.epochs,args.samples_per_epoch,args.patch_size,args.batch_size,args.accumulate_grad_batches,args.row_chunk)<1:
        raise ValueError("Budgets must be positive")
    if args.patch_size%8 or args.num_workers<0 or args.samples_per_epoch%(args.batch_size*args.accumulate_grad_batches):
        raise ValueError("Patch must divide by8; workers >=0; complete effective batches required")
    if not all(math.isfinite(v) and v>0 for v in (args.lr,args.new_module_lr)):
        raise ValueError("LRs must be positive and finite")
    paths={key:str(getattr(args,key).resolve(strict=True)) for key in ("init_ckpt","train_root","lists_root")}
    list_hash={name:file_digest(Path(paths["lists_root"])/name) for name in (
        "noisy/denoise.txt","rainy/rainTrain.txt","hazy/hazy_outside.txt")}
    return dict(version=1,arm=arm,tag=args.tag,**paths,source_sha256=file_digest(args.init_ckpt),
                epochs=args.epochs,samples_per_epoch=args.samples_per_epoch,patch_size=args.patch_size,
                batch_size=args.batch_size,accumulate=args.accumulate_grad_batches,num_workers=args.num_workers,
                seed=args.seed,base_lr=args.lr,new_lr=args.new_module_lr,row_chunk=args.row_chunk,
                precision="bf16-mixed",schedule="constant",optimizer_policy="restart_AdamW_for_ALL_arms",
                loss="L1",sampling="uniform_restoration",validation_fraction=.1,
                tasks=["denoise_25","derain","dehaze","deblur","enhance"],
                lists_sha256=list_hash,code_sha256={n:file_digest(ROOT/n) for n in SOURCES})


def directories(cfg):
    name=f"{cfg['tag']}-{cfg['arm']}"
    return ROOT/"experiment_results/coherent_band_recovery"/cfg["tag"]/cfg["arm"], ROOT/"experiment_checkpoints"/name


def inspect_existing(cfg,resume):
    results,checkpoints=directories(cfg)
    path=results/"configuration.json"
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise RuntimeError(f"Recipe changed: {path}; restore matching flags or use a new tag")
    if resume and (not path.is_file() or not (checkpoints/"last.ckpt").is_file()):
        raise RuntimeError(f"No resumable phase: {checkpoints}")
    if not resume and (checkpoints.exists() and any(checkpoints.iterdir())):
        raise RuntimeError(f"Checkpoints exist: {checkpoints}; use --resume, never overwrite")
    if not path.exists() and results.exists() and any(results.iterdir()):
        raise RuntimeError(f"Unknown nonempty result directory: {results}")
    return path


def main():
    args=parser().parse_args()
    if len(set(args.arms))!=len(args.arms):raise ValueError("No duplicate arms")
    jobs=[]
    for arm in args.arms:
        cfg=recipe(args,arm); path=inspect_existing(cfg,args.resume)
        command=[sys.executable,"-u","-m","experiments.coherent_band_recovery.train","--config",str(path)]
        if args.resume:command.append("--resume")
        jobs.append((cfg,path,command))
        print(f"[{arm}] {shlex.join(command)}",flush=True)
    print(f"Additional {args.epochs} epochs/arm; {args.samples_per_epoch//args.batch_size} microbatches/epoch; "
          f"{args.samples_per_epoch//(args.batch_size*args.accumulate_grad_batches)} updates/epoch; "
          f"batch{args.batch_size} x accumulation{args.accumulate_grad_batches}.\n"
          f"Full active backbone UNFROZEN; constant pretrained LR={args.lr:g}, new LR={args.new_module_lr:g}; "
          "L1 only, uniform five tasks, sigma25 only.\n"
          "Fresh phase restarts AdamW for EVERY arm; --resume restores this phase's AdamW. "
          "Best macro + last only; full crop validation each epoch; reports every5; no automatic LR decay/early stopping.",flush=True)
    if args.dry_run:return
    if args.preflight_only:
        import torch
        from .training import optimizer_groups
        torch.set_num_threads(2)
        for cfg,_,_ in jobs:
            net,_,meta=load_arm(cfg)
            _,report=optimizer_groups(net,cfg["base_lr"],cfg["new_lr"])
            print(json.dumps(dict(arm=cfg["arm"],source=meta,trainability=report),indent=2),flush=True)
            del net
        for split,ds in zip(("train","validation"),datasets(jobs[0][0])):
            seen=set()
            for i,sample in enumerate(ds.base.sample_ids):
                if sample["de_type"] in seen:continue
                _,x,y=ds[(i,123)] if ds.training else ds[i]
                if x.shape!=y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                    raise RuntimeError("Bad real data pair")
                seen.add(sample["de_type"])
            print(f"CPU {split} real-pair check complete: {sorted(seen)}",flush=True)
        return
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/".coherent_band_recovery.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,command in jobs:
            check_gpu_idle();inspect_existing(cfg,args.resume)
            if not path.exists():atomic_json(path,cfg)
            subprocess.run(command,cwd=ROOT,check=True)


if __name__=="__main__":main()
