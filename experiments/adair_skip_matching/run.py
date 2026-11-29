"""Offline AdaIR+AFEM skip study: local/match by default, control optional.

Dry-run is strictly read-only.
"""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys

from experiments.official_msfn.run import ensure_gpu_idle
from .model import ARMS, DEFAULT_ARMS
from .runtime import ROOT, DEFAULT_SOURCE, inspect_source, configuration, save_configuration


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="adair-afem-skip-v1")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(DEFAULT_ARMS))
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-5, help="Existing frequency parameters")
    p.add_argument("--backbone-lr", type=float, default=5e-6)
    p.add_argument("--new-module-lr", type=float, default=5e-5, help="EXISTING AFEM/Star/TKSA adapter parameters")
    p.add_argument("--skip-lr", type=float, default=5e-5, help="New skip selectors only")
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--descriptor-dim", type=int, default=8)
    p.add_argument("--kernel-size", type=int, default=3)
    p.add_argument("--row-chunk", type=int, default=16)
    p.add_argument("--center-bias", type=float, default=4.)
    p.add_argument("--compatibility-weight", type=float, default=.5)
    p.add_argument("--migration-updates", type=int, default=1536, help="4 of20 epochs by default; no learned gamma")
    p.add_argument("--precision", choices=("bf16-mixed", "32-true"), default="bf16-mixed")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--phase", choices=("train", "prepare", "report"), default="train")
    p.add_argument("--dry-run", action="store_true")
    return p


def configurations(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) or len(set(args.arms)) != len(args.arms):
        raise ValueError("Simple tag and unique arms required")
    if min(args.epochs, args.groups, args.descriptor_dim, args.row_chunk) < 1 or 48 % args.groups:
        raise ValueError("Positive dimensions, groups dividing48 required")
    if args.kernel_size < 3 or args.kernel_size % 2 != 1 or args.num_workers < 0:
        raise ValueError("Odd kernel>=3 and nonnegative workers required")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.backbone_lr, args.new_module_lr, args.skip_lr)):
        raise ValueError("Positive finite rates required")
    if args.migration_updates < 0 or (any(a != "control" for a in args.arms) and args.migration_updates >= args.epochs*384):
        raise ValueError("Budget must include a fully migrated phase")
    if not math.isfinite(args.center_bias) or not math.isfinite(args.compatibility_weight) or args.compatibility_weight < 0:
        raise ValueError("Invalid selection coefficients")
    source = inspect_source(args.source)
    return [configuration(args, arm, source) for arm in args.arms]


def main():
    args = parser().parse_args()
    for cfg in configurations(args):
        path = Path(cfg["report_directory"]) / "configuration.json"
        command = [sys.executable, "-u", "-m", "experiments.adair_skip_matching.train", "--study-config", str(path)]
        print(shlex.join(command), flush=True)
        print(json.dumps({k:cfg[k] for k in ("arm", "source_afem_epoch", "epochs", "patch_size", "backbone_lr", "lr", "new_module_lr", "skip_lr")}), flush=True)
        if args.dry_run:
            continue
        if args.phase == "report":
            for p in sorted(path.parent.glob("full-validation-*.json")):
                data = json.loads(p.read_text())
                print(p.name, data["score"], data["delta_vs_source"], flush=True)
            continue
        if args.phase == "train":
            ensure_gpu_idle()
        path.parent.mkdir(parents=True, exist_ok=True)
        with (path.parent / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            save_configuration(path, cfg)
            if args.phase == "train":
                subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
