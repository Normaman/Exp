"""Explicit fresh, matched-budget arms; never start training on import."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

from experiments.cross_band_kernel import run as common
from experiments.lifting_recovery.run import default_source
from experiments.afr_fre.foreground import terminal_command
from utils.evaluation_progress import atomic_json, file_digest
from .operators import ARMS

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="fmr-fre-v1")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=["full"])
    for name in ("init-ckpt", "train-root", "lists-root"):
        p.add_argument("--"+name, type=Path)
    for name, value in (("epochs", 30), ("samples-per-epoch", 3072), ("patch-size", 192),
                        ("batch-size", 2), ("accumulate-grad-batches", 4), ("num-workers", 2), ("seed", 20261013)):
        p.add_argument("--"+name, type=int, default=value)
    for name, value in (("backbone-lr", 5e-6), ("retained-lr", 1e-5), ("new-module-lr", 5e-5)):
        p.add_argument("--"+name, type=float, default=value)
    p.add_argument("--precision", choices=("bf16-mixed", "32-true"), default="bf16-mixed")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--audit-per-task", type=int, default=1)
    p.add_argument("--audit-output", type=Path)
    return p


def recipe(args, arm):
    if not args.arms or len(set(args.arms)) != len(args.arms) or arm not in args.arms:
        raise ValueError("Distinct arms required")
    try:
        server = Path("/root/autodl-tmp/data_reduced/Train").is_dir()
    except PermissionError:
        server = False
    train = args.train_root or (Path("/root/autodl-tmp/data_reduced/Train") if server else ROOT/"data_reduced/Train")
    values = dict(vars(args), arm="full", init_ckpt=args.init_ckpt or default_source(), train_root=train,
                  lists_root=args.lists_root or train.parent/"lists", fit_updates=0, fit_eval_interval=128, fit_lr=2e-4)
    cfg = common.recipe(SimpleNamespace(**values))
    dependencies = ("experiments/coherent_band_recovery/training.py", "experiments/cross_band_kernel/train.py",
        "experiments/afr_fre/train.py", "experiments/local_band_transfer_v2/cached_validation.py",
        "experiments/local_band_transfer_v2/operators.py", "experiments/joint_band_recovery/model.py",
        "experiments/fmr_fre/operators.py")
    cfg.update(study="fmr_fre", arm=arm, audit_crops_per_task=10,
        paper="FMRNet: Image Deraining via Frequency Mutual Revision, AAAI 2024",
        upstream_source="https://raw.githubusercontent.com/kuijiang94/FMRNet/main/FMRNet.py",
        inspected_upstream_sha256="d51beb8cba9876d08dc9678b615ba3afbbcf5f0da49456c5577f9e97fc607150",
        revision_depths=[3,3,3], hidden_widths=[96,96,48],
        initialization="AFEM best26; original para1/para2; zero final readout; no fit; NOT full source equivalent",
        fre_representation="Haar; LL guidance; sequential candidate mutual revision; prior feedback; learned four-band updates",
        comparison="self=MAB query and K/V from same updated candidate; no_feedback=prior feedback edge zero; full=all edges; matched capacity/seed",
        code_sha256={**cfg["code_sha256"], **{n:file_digest(ROOT/n) for n in dependencies},
            **{str(p.relative_to(ROOT)):file_digest(p) for p in (ROOT/"experiments/fmr_fre").glob("*.py")}})
    return cfg


def directories(cfg):
    return (ROOT/"experiment_results/fmr_fre"/cfg["tag"]/cfg["arm"],
            ROOT/"experiment_checkpoints"/(cfg["tag"]+"-"+cfg["arm"]))


def check_job(cfg, resume):
    results, weights = directories(cfg)
    path = results/"configuration.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError("Changed recipe; choose a fresh tag")
    if not path.exists() and ((results.exists() and any(results.iterdir())) or (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError("Unrecognized files; refusing overwrite")
    if resume and (not path.exists() or not (weights/"last.ckpt").is_file()):
        raise RuntimeError("No native complete-epoch checkpoint: "+str(weights))
    if not resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError("Existing weights; use --resume with the SAME selected arm")
    return path


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    if args.audit_output and (not args.audit_only or len(args.arms) != 1):
        raise ValueError("--audit-output requires exactly one --audit-only arm")
    jobs = []
    for arm in args.arms:
        cfg = recipe(args, arm)
        path = check_job(cfg, args.resume)
        command = [sys.executable, "-u", "-m", "experiments.fmr_fre.train", "--config", str(path)]
        if args.resume:
            command.append("--resume")
        jobs.append((cfg, path, command))
        print(shlex.join(command), flush=True)
    print(f"Selected {args.arms}; {args.epochs} epochs EACH ({len(jobs)*args.epochs} total arm-epochs).\n"
        "Three COMPLETE Fre replacements. Same AFEM source; fixed Haar; zero readouts; no fitting.\n"
        "No old FFT guide CA / FreRefine / tail CA. FMRNet-inspired, NOT official reproduction.\n"
        "self=replace cross-candidate attention with self attention; no_feedback=remove prior feedback;\n"
        "full=prior-guided sequential mutual revision. Matched parameter counts and RNG.\n"
        "All active backbone unfrozen; L1, five equiprobable families, sigma25 only.\n"
        f"Constant LR {args.backbone_lr:g}/{args.retained_lr:g}/{args.new_module_lr:g}; "
        f"patch{args.patch_size}; batch{args.batch_size} x accumulate{args.accumulate_grad_batches}.\n"
        "Full pre-update validation; five-epoch reports only, no LR decay or automatic early stop.", flush=True)
    if args.dry_run:
        return
    if args.audit_only:
        from .audit import audit_initialization
        for cfg, _, _ in jobs:
            if args.audit_output and args.audit_output.exists():
                raise FileExistsError(args.audit_output)
            report = audit_initialization(cfg, args.audit_per_task)
            if args.audit_output:
                atomic_json(args.audit_output, report)
            print(json.dumps(report), flush=True)
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError("Run directly in a terminal without nohup/pipe/redirection")
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/".fmr_fre.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg, path, command in jobs:
            check_gpu_idle()
            check_job(cfg, args.resume)
            if not path.exists():
                atomic_json(path, cfg)
            try:
                subprocess.run(terminal_command(command, path.parent/"console.log"), cwd=ROOT, check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
