"""User-launched, scale-safe A/B/C; fresh 20 epochs each, no teacher fit."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from experiments.fre_reset_ablation import run as old
from experiments.afr_fre.foreground import terminal_command
from experiments.coherent_band_recovery.training import identity
from utils.evaluation_progress import atomic_json,file_digest
from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = old.parser()
    p.description = __doc__
    p.set_defaults(tag="fre-scale-reset-abc-v2",epochs=20)
    p.add_argument("--audit-only",action="store_true",help="Read-only initial metric/amplitude audit; NO training")
    p.add_argument("--audit-device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--audit-per-task",type=int,default=2)
    p.add_argument("--audit-full",action="store_true",help="All fixed validation crops instead of a small audit")
    p.add_argument("--audit-output",type=Path,help="Optional NEW JSON report path; never overwrite")
    return p


def recipe(args,arm):
    cfg = old.recipe(args,arm)
    dependencies = ("experiments/fre_reset_ablation/model.py","experiments/fre_reset_ablation/run.py",
                    "experiments/fre_reset_ablation/train.py","experiments/lifting_recovery/operators.py")
    cfg.update(study="fre_scale_reset",version=2,
        initialization="AFEM source non-Fre + source para2; fresh internal Fre and para1=0; NO teacher fit",
        initial_scale="para1=0; para2 copied identically from original AFEM source for A/B/C",
        skip_scale_lr_group="retained_adapters",initial_audit="full fixed validation before first update; numerical amplitude guard only",
        code_sha256={**cfg["code_sha256"],**{n:file_digest(ROOT/n) for n in dependencies},
            **{str(p.relative_to(ROOT)):file_digest(p) for p in (ROOT/"experiments/fre_scale_reset").glob("*.py")}})
    return cfg


def directories(cfg):
    return ROOT/"experiment_results/fre_scale_reset"/cfg["tag"]/cfg["arm"],ROOT/"experiment_checkpoints"/(cfg["tag"]+"-"+cfg["arm"])


def job_status(cfg,resume):
    results,weights = directories(cfg)
    path = results/"configuration.json"
    paired = {k:v for k,v in cfg.items() if k != "arm"}
    for arm in ARMS:
        other = results.parent/arm/"configuration.json"
        if other.exists() and {k:v for k,v in json.loads(other.read_text()).items() if k != "arm"} != paired:
            raise RuntimeError("Changed shared A/B/C protocol; choose a new tag")
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError("Changed recipe; choose a new tag")
    if not path.exists() and ((results.exists() and any(results.iterdir())) or (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError("Unrecognized files; refusing overwrite")
    if (results/"complete.json").exists():
        if not resume:
            raise RuntimeError("Completed arm exists; use --resume to skip")
        if json.loads((results/"complete.json").read_text()).get("recipe_sha256") != identity(cfg):
            raise RuntimeError("Invalid completion record")
        return "complete"
    if weights.exists() and any(weights.iterdir()):
        if not resume or not (weights/"last.ckpt").is_file():
            raise RuntimeError("Existing weights; --resume requires completed-epoch last.ckpt")
        return "resume"
    return "fresh"


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    jobs = [recipe(args,arm) for arm in args.arms]
    for cfg in jobs:
        status = job_status(cfg,args.resume)
        command = [sys.executable,"-u","-m","experiments.fre_scale_reset.train","--config",str(directories(cfg)[0]/"configuration.json")]
        if status == "resume":
            command.append("--resume")
        print(status,shlex.join(command),flush=True)
    cfg = jobs[0]
    print(f"SCALE-SAFE A/B/C: source para2 preserved, para1=0, fresh internal operators; NOT identity Fre.\n"
          f"{cfg['epochs']} NEW epochs EACH, no fit; all active backbone unfrozen; L1; constant "
          f"LR {cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}; preserved para2 uses retained LR.\n"
          f"{cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate'])} updates/epoch, patch{cfg['patch_size']}, "
          f"batch{cfg['batch_size']} x accumulate{cfg['accumulate']}; five uniform families, noise25 only.\n"
          "Full initial validation + raw amplitude audit BEFORE first update. Five-epoch reports, no automatic LR decay/early stop.\n"
          "This is a NEW study, never resume damaged v1 reset weights.",flush=True)
    if args.dry_run:
        return
    if args.preflight_only or args.audit_only:
        from .audit import audit_initialization
        if args.audit_output and args.audit_output.exists():
            raise FileExistsError(args.audit_output)
        report = audit_initialization(cfg,args.audit_device,args.audit_per_task,args.audit_full)
        if args.audit_output:
            atomic_json(args.audit_output,report)
        print("INITIALIZATION AUDIT: "+json.dumps(report),flush=True)
        return
    if args.audit_output or args.audit_full or args.audit_device != "cpu" or args.audit_per_task != 2:
        raise ValueError("Audit settings require --audit-only or --preflight-only")
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError("Run directly in a terminal, no nohup/pipe/redirection")
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/".fre_scale_reset.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg in jobs:
            status = job_status(cfg,args.resume)
            if status == "complete":
                print("SKIP completed",cfg["arm"],flush=True)
                continue
            check_gpu_idle()
            results,_ = directories(cfg)
            path = results/"configuration.json"
            if not path.exists():
                atomic_json(path,cfg)
            command = [sys.executable,"-u","-m","experiments.fre_scale_reset.train","--config",str(path)]
            if status == "resume":
                command.append("--resume")
            try:
                subprocess.run(terminal_command(command,results/"console.log"),cwd=ROOT,check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
