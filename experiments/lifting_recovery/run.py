"""Paired study: common FIXED-Haar migration, then independent arm training."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
from types import SimpleNamespace
import subprocess
import sys

from utils.evaluation_progress import atomic_json,file_digest
from experiments.cross_band_kernel import run as common
from experiments.afr_fre.foreground import terminal_command
from .operators import ARMS

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag",default="lifting-recovery-v1")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=["lifting"])
    p.add_argument("--init-ckpt",type=Path)
    p.add_argument("--train-root",type=Path)
    p.add_argument("--lists-root",type=Path)
    for name,default in (("epochs",50),("samples-per-epoch",3072),("patch-size",192),("batch-size",2),
                         ("accumulate-grad-batches",4),("num-workers",2),("seed",20261013),
                         ("fit-updates",512),("fit-eval-interval",128)):
        p.add_argument("--"+name,type=int,default=default)
    for name,default in (("backbone-lr",5e-6),("retained-lr",1e-5),("new-module-lr",5e-5),("fit-lr",2e-4)):
        p.add_argument("--"+name,type=float,default=default)
    p.add_argument("--precision",choices=("bf16-mixed","32-true"),default="bf16-mixed")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--preflight-only",action="store_true")
    return p


def default_source():
    options = [ROOT/"ckpt/cross-band-kernel-source-afem-best26.pt",
        ROOT/"experiment_checkpoints/bottleneck-afem-high-lr-20ep-v1-rfem_afem-plus20-seed20261013/best-balanced-025-0.2854.ckpt"]
    for path in options:
        if path.is_file():
            return path
    raise FileNotFoundError("AFEM-best26 source missing; pass --init-ckpt with the native RFEM+AFEM combination")


def recipe(args,arm):
    if not args.arms or len(set(args.arms))!=len(args.arms):
        raise ValueError("Distinct arms required")
    try:
        server = Path("/root/autodl-tmp/data_reduced/Train").is_dir()
    except PermissionError:
        server = False
    train = args.train_root or (Path("/root/autodl-tmp/data_reduced/Train") if server else ROOT/"data_reduced/Train")
    values = dict(vars(args),arm="full")
    values.update(init_ckpt=args.init_ckpt or default_source(),train_root=train,
                  lists_root=args.lists_root or train.parent/"lists")
    cfg = common.recipe(SimpleNamespace(**values))
    cfg.update(arm=arm,initialization="shared bounded FIXED-Haar core fit; identical arm outputs verified before training",
        study="lifting_recovery",formal_start="fresh optimizer per arm; native resume preserves full state",
        code_sha256={**cfg["code_sha256"],**{str(p.relative_to(ROOT)):file_digest(p)
            for p in (ROOT/"experiments/lifting_recovery").glob("*.py")}})
    return cfg


def directories(cfg):
    return (ROOT/"experiment_results/lifting_recovery"/cfg["tag"]/cfg["arm"],
            ROOT/"experiment_checkpoints"/(cfg["tag"]+"-"+cfg["arm"]))


def common_configuration(cfg):
    return dict(cfg,arm="fixed")


def common_directory(cfg):
    return ROOT/"experiment_results/lifting_recovery"/cfg["tag"]/"preparation"


def check_job(cfg,resume):
    results,weights = directories(cfg)
    path = results/"configuration.json"
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise RuntimeError("Changed recipe; choose another --tag")
    last = weights/"last.ckpt"
    if resume and not last.exists():
        raise RuntimeError("No completed-epoch checkpoint for this arm: "+str(last))
    if not resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError("Existing trained arm; use --resume or select the next --arms")
    if not path.exists() and results.exists() and any(results.iterdir()):
        raise RuntimeError("Unrecognized nonempty results directory; choose another --tag")
    return path


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    jobs = []
    for arm in args.arms:
        cfg = recipe(args,arm)
        path = check_job(cfg,args.resume)
        command = [sys.executable,"-u","-m","experiments.lifting_recovery.train","--config",str(path)]
        if args.resume:
            command.append("--resume")
        jobs.append((cfg,path,command))
        print(shlex.join(command),flush=True)
    cfg = jobs[0][0]
    print(f"{args.arms}: {cfg['epochs']} NEW epochs EACH, total {cfg['epochs']*len(args.arms)} arm-epochs.\n"
          f"Three COMPLETE Fre replacements; no old FFT guide attention, FreRefine, or tail attention.\n"
          f"Shared FIXED-Haar migration <= {cfg['fit_updates']} updates, then verify equal initial outputs.\n"
          f"All active backbone unfrozen; constant LR {cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}. "
          f"L1, patch{cfg['patch_size']}, batch{cfg['batch_size']} x accumulate{cfg['accumulate']}; "
          f"{cfg['samples_per_epoch']//cfg['batch_size']} batches/epoch.\n"
          "Five equally sampled families; sigma25 only; fixed grouped10% validation; five-epoch reports, no LR decay/early stop.",flush=True)
    if args.dry_run:
        return
    if args.preflight_only:
        import torch
        from experiments.coherent_band_recovery.training import datasets
        from experiments.bottleneck_afem.model import AdaIR as Source
        from train_experiment import load_model_weights
        torch.set_num_threads(2)
        source = Source()
        source.load_state_dict(load_model_weights(Path(cfg["init_ckpt"])),strict=True)
        for label,data in zip(("train","validation"),datasets(cfg)):
            seen = set()
            for index,sample in enumerate(data.base.sample_ids):
                if sample["de_type"] in seen:
                    continue
                _,x,y = data[(index,cfg["seed"])] if data.training else data[index]
                if x.shape!=y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                    raise RuntimeError("Invalid real pair")
                seen.add(sample["de_type"])
            print(label,len(data),"real pairs checked",sorted(seen),flush=True)
        print("No training/fitting started",flush=True)
        return
    if not sys.stdout.isatty() or not sys.stdin.isatty():
        raise RuntimeError("Run in an interactive terminal without nohup/redirection/pipe")
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/".lifting_recovery.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,command in jobs:
            check_gpu_idle()
            check_job(cfg,args.resume)
            if not path.exists():
                atomic_json(path,cfg)
            try:
                subprocess.run(terminal_command(command,path.parent/"console.log"),cwd=ROOT,check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None


if __name__=="__main__":
    main()
