"""differential wide-value/local-matching Fre study; one user-launched arm at a time."""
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
from experiments.coherent_band_recovery.training import identity
from experiments.afr_fre.foreground import terminal_command
from utils.evaluation_progress import atomic_json,file_digest
from .operators import ARMS

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag",default="target-band-differential-v1")
    p.add_argument("--arm",choices=ARMS,default="proposal")
    p.add_argument("--init-ckpt",type=Path)
    p.add_argument("--train-root",type=Path)
    p.add_argument("--lists-root",type=Path)
    for name,value in (("epochs",30),("samples-per-epoch",3072),("patch-size",192),("batch-size",2),
        ("accumulate-grad-batches",4),("num-workers",2),("seed",20261013)):
        p.add_argument("--"+name,type=int,default=value)
    for name,value in (("backbone-lr",5e-6),("retained-lr",1e-5),("new-module-lr",5e-5)):
        p.add_argument("--"+name,type=float,default=value)
    p.add_argument("--precision",choices=("bf16-mixed","32-true"),default="bf16-mixed")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--audit-only",action="store_true",help="CPU initialization metrics only; NO training")
    p.add_argument("--audit-per-task",type=int,default=1)
    p.add_argument("--audit-output",type=Path)
    return p


def recipe(args):
    try:
        server = Path("/root/autodl-tmp/data_reduced/Train").is_dir()
    except PermissionError:
        server = False
    train = args.train_root or (Path("/root/autodl-tmp/data_reduced/Train") if server else ROOT/"data_reduced/Train")
    values = dict(vars(args),arm="full",init_ckpt=args.init_ckpt or default_source(),train_root=train,
        lists_root=args.lists_root or train.parent/"lists",fit_updates=0,fit_eval_interval=128,fit_lr=2e-4)
    cfg = common.recipe(SimpleNamespace(**values))
    dependencies = ("experiments/coherent_band_recovery/training.py","experiments/cross_band_kernel/train.py",
        "experiments/afr_fre/train.py","experiments/local_band_transfer_v2/cached_validation.py",
        "experiments/joint_band_recovery/operators.py","experiments/joint_band_recovery/model.py")
    cfg.update(study="target_band_differential",arm=args.arm,
        initialization="best AFEM source; original para1/para2; ZERO new readouts only; no teacher fit",
        initial_audit="full fixed validation and raw amplitude before first update",audit_crops_per_task=10,
        fre_representation="Haar; target-specific signed calibrated local differences; mean-only LL DC; no old Fre/RGB bias",
        matching_control="raw=centered raw values; uncalibrated=no magnitude calibration; positive=nonnegative kernels; proposal=full",
        code_sha256={**cfg["code_sha256"],**{n:file_digest(ROOT/n) for n in dependencies},
            **{str(p.relative_to(ROOT)):file_digest(p) for p in (ROOT/"experiments/target_band_differential").glob("*.py")}})
    return cfg


def directories(cfg):
    return ROOT/"experiment_results/target_band_differential"/cfg["tag"],ROOT/"experiment_checkpoints"/cfg["tag"]


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    cfg = recipe(args)
    results,weights = directories(cfg)
    path = results/"configuration.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError("Changed recipe; choose a fresh tag")
    if not path.exists() and ((results.exists() and any(results.iterdir())) or (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError("Unrecognized files; refusing overwrite")
    if args.resume and not (weights/"last.ckpt").is_file():
        raise RuntimeError("No completed-epoch native checkpoint to resume")
    if not args.resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError("Existing weights; use --resume")
    command = [sys.executable,"-u","-m","experiments.target_band_differential.train","--config",str(path)]
    if args.resume:
        command.append("--resume")
    print(shlex.join(command),flush=True)
    print(f"ONE differential {cfg['arm']} experiment, {cfg['epochs']} epochs; NOT A/B/C reset.\n"
        "Three COMPLETE Fre replacements: calibrated local Haar differences, target-specific signed kernels and mean-only LL DC.\n"
        "NO soft FFT bands / old guide CA / FreRefine / terminal CA. Keep existing Star/TKSA/RFEM/AFEM carrier.\n"
        f"Original para1/para2, zero transport/DC readouts without cascaded gates; no fit. Whole active backbone unfrozen; constant LR "
        f"{cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}.\n"
        f"L1, patch{cfg['patch_size']}, batch{cfg['batch_size']} x accumulate{cfg['accumulate']}, "
        f"{cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate'])} updates/epoch; noise25 + four other families.\n"
        "Full pre-update validation, five-epoch reports; no automatic LR decay/early stop.",flush=True)
    if args.dry_run:
        return
    if args.audit_only:
        from .audit import audit_initialization
        if args.audit_output and args.audit_output.exists():
            raise FileExistsError(args.audit_output)
        report = audit_initialization(cfg,args.audit_per_task)
        if args.audit_output:
            atomic_json(args.audit_output,report)
        print("READ-ONLY INITIAL AUDIT: "+json.dumps(report),flush=True)
        return
    if args.audit_output:
        raise ValueError("--audit-output requires --audit-only")
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError("Run directly in a terminal without nohup/pipe/redirection")
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/".target_band_differential.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_gpu_idle()
        if not path.exists():
            atomic_json(path,cfg)
        try:
            subprocess.run(terminal_command(command,results/"console.log"),cwd=ROOT,check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
