"""Offline A/B/C complete-module reset study. No teacher fitting or LR decay."""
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
from experiments.afr_fre.foreground import terminal_command
from experiments.lifting_recovery.run import default_source
from utils.evaluation_progress import atomic_json, file_digest
from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="fre-reset-abc-v1")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--init-ckpt", type=Path)
    p.add_argument("--train-root", type=Path)
    p.add_argument("--lists-root", type=Path)
    for name,value in (("epochs",20),("samples-per-epoch",3072),("patch-size",192),
                       ("batch-size",2),("accumulate-grad-batches",4),("num-workers",2),("seed",20261013)):
        p.add_argument("--"+name, type=int, default=value)
    for name,value in (("backbone-lr",5e-6),("retained-lr",1e-5),("new-module-lr",5e-5)):
        p.add_argument("--"+name, type=float, default=value)
    p.add_argument("--precision", choices=("bf16-mixed","32-true"), default="bf16-mixed")
    p.add_argument("--resume", action="store_true", help="Skip completed arms, resume last.ckpt or start untouched arms")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preflight-only", action="store_true", help="CPU data/pair/model equality checks; no training")
    return p


def recipe(args, arm):
    if not args.arms or len(set(args.arms)) != len(args.arms):
        raise ValueError("Use distinct arms")
    try:
        server = Path("/root/autodl-tmp/data_reduced/Train").is_dir()
    except PermissionError:
        server = False
    train = args.train_root or (Path("/root/autodl-tmp/data_reduced/Train") if server else ROOT/"data_reduced/Train")
    values = dict(vars(args), arm="full", init_ckpt=args.init_ckpt or default_source(),
        train_root=train, lists_root=args.lists_root or train.parent/"lists",
        fit_updates=0, fit_eval_interval=128, fit_lr=2e-4)
    cfg = common.recipe(SimpleNamespace(**values))
    dependencies = ("experiments/lifting_recovery/operators.py",
        "experiments/coherent_band_recovery/training.py", "experiments/cross_band_kernel/train.py",
        "experiments/afr_fre/train.py", "experiments/local_band_transfer_v2/cached_validation.py")
    cfg.update(study="fre_reset_ablation", arm=arm, initialization="all three complete Fre fresh; no source Fre copying; no fit",
        initial_scale="para1=0, para2=1 for A/B/C", a_frequency="source architecture soft FFT masks; NOT official hard MGB",
        audit_crops_per_task=10,
        code_sha256={**cfg["code_sha256"], **{n:file_digest(ROOT/n) for n in dependencies},
                     **{str(p.relative_to(ROOT)):file_digest(p) for p in (ROOT/"experiments/fre_reset_ablation").glob("*.py")}})
    return cfg


def directories(cfg):
    return ROOT/"experiment_results/fre_reset_ablation"/cfg["tag"]/cfg["arm"], ROOT/"experiment_checkpoints"/(cfg["tag"]+"-"+cfg["arm"])


def job_status(cfg, resume):
    results, weights = directories(cfg)
    path = results/"configuration.json"
    paired = {k:v for k,v in cfg.items() if k != "arm"}
    for arm in ARMS:
        other = results.parent/arm/"configuration.json"
        if other.exists() and {k:v for k,v in json.loads(other.read_text()).items() if k != "arm"} != paired:
            raise RuntimeError("Changed shared A/B/C protocol; use a new tag: "+str(other))
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError("Changed recipe; use a new tag: "+str(path))
    if not path.exists() and ((results.exists() and any(results.iterdir())) or (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError("Unrecognized experiment files; refusing overwrite")
    if (results/"complete.json").exists():
        if not resume:
            raise RuntimeError("Completed arm exists; use --resume to skip it")
        done = json.loads((results/"complete.json").read_text())
        if done.get("recipe_sha256") != common_identity(cfg):
            raise RuntimeError("Invalid completion recipe")
        return "complete"
    if weights.exists() and any(weights.iterdir()):
        if not resume or not (weights/"last.ckpt").is_file():
            raise RuntimeError("Existing weights; --resume needs a completed-epoch last.ckpt")
        return "resume"
    return "fresh"


def common_identity(cfg):
    from experiments.coherent_band_recovery.training import identity
    return identity(cfg)


def preflight(cfg):
    import torch
    from experiments.coherent_band_recovery.training import datasets
    from train_experiment import load_model_weights
    from .model import AdaIR, initialization_record, optimizer_groups
    torch.set_num_threads(2)
    train, val = datasets(cfg)
    for label,data in (("train",train),("validation",val)):
        seen = set()
        for index,sample in enumerate(data.base.sample_ids):
            task = sample["de_type"]
            if task in seen:
                continue
            _,x,y = data[(index,cfg["seed"])] if data.training else data[index]
            if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise RuntimeError("Invalid real pair")
            seen.add(task)
        print(label, len(data), sorted(seen), flush=True)
    state = load_model_weights(Path(cfg["init_ckpt"]))
    examples = [val[0][1][None], torch.rand(1,3,32,32,generator=torch.Generator().manual_seed(11))]
    expected, first = None, None
    for arm in ARMS:
        net = AdaIR(configuration="fre_reset_"+arm, source_state=state, reset_seed=cfg["seed"]).eval()
        optimizer_groups(net,cfg["backbone_lr"],cfg["retained_lr"],cfg["new_lr"])
        report = initialization_record(net)
        with torch.no_grad():
            outputs = [net(x) for x in examples]
        if expected is None:
            expected, first = outputs, report
        elif report["non_fre_sha256"] != first["non_fre_sha256"] or any(not torch.equal(x,y) for x,y in zip(outputs,expected)):
            raise RuntimeError("Unequal initial backbone/outputs")
        if arm == "B":
            b_hash = report["reset_fre_sha256"]
        if arm == "C" and report["reset_fre_sha256"] != b_hash:
            raise RuntimeError("B/C fresh tensors differ")
        print("CPU PREFLIGHT", json.dumps(report), flush=True)
        del net
    print("A/B/C initial outputs identical on two inputs; B/C tensors identical. No training/fitting/files created.",flush=True)


def main():
    args = parser().parse_args()
    os.chdir(ROOT)
    jobs = [recipe(args,arm) for arm in args.arms]
    for cfg in jobs:
        status = job_status(cfg,args.resume)
        path = directories(cfg)[0]/"configuration.json"
        command = [sys.executable,"-u","-m","experiments.fre_reset_ablation.train","--config",str(path)]
        if status == "resume":
            command.append("--resume")
        print(status, shlex.join(command), flush=True)
    cfg = jobs[0]
    print(f"A=reset soft-band original Fre; B=fixed Haar; C=learned lifting. All THREE complete Fre reset.\n"
          f"Same pretrained non-Fre tensors; B/C same fresh tensors; no teacher fitting.\n"
          f"{cfg['epochs']} epochs EACH; {cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate'])} updates/epoch; "
          f"constant LR {cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}.\n"
          "All active backbone unfrozen, L1, five equally sampled tasks, noise25 only, five-epoch reports; no automatic LR decay/early stop.",flush=True)
    if args.dry_run:
        return
    if args.preflight_only:
        preflight(cfg)
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError("Run directly in a terminal without nohup/pipe/redirection")
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/".fre_reset_ablation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg in jobs:
            status = job_status(cfg,args.resume)
            if status == "complete":
                print("SKIP complete",cfg["arm"],flush=True)
                continue
            check_gpu_idle()
            results,_ = directories(cfg)
            path = results/"configuration.json"
            if not path.exists():
                atomic_json(path,cfg)
            command = [sys.executable,"-u","-m","experiments.fre_reset_ablation.train","--config",str(path)]
            if status == "resume":
                command.append("--resume")
            try:
                subprocess.run(terminal_command(command,results/"console.log"),cwd=ROOT,check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
