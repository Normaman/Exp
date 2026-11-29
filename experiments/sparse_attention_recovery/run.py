"""Prepare an auditable schedule transition; train only when invoked offline.

Original checkpoints/code are NEVER overwritten. Epoch numbers remain absolute:
e.g. resume after epoch 12, warm up during epoch 13, finish five extra epochs at 17.
The first of the five additional epochs is the LR recovery warmup.
"""

import argparse
import copy
import fcntl
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

import torch

from experiments.sparse_attention import run as original
from experiments.sparse_attention.runtime import ROOT, source_digest, training_data_digest
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .train import SCHEDULE, implementation_digest, validate_checkpoint

DEFAULT_SOURCE = ROOT / "experiment_checkpoints/sparse-attention-sparse-attention-v1-b2-tksa-15-seed20261013/last.ckpt"


def prepare_payload(checkpoint, *, source_path, source_sha, extra_epochs, implementation_sha):
    if extra_epochs < 2:
        raise ValueError("Need at least one warmup and one constant-LR epoch")
    hp = checkpoint["hyper_parameters"]
    if hp.get("lr_recovery") or hp.get("model_variant") != "cart_ablation_sparse_attention_tksa":
        raise ValueError("Expected an original TKSA stage, not an existing recovery stage")
    if hp.get("lr_schedule") != "groupwise_step_warmup_cosine":
        raise ValueError("Unexpected source schedule")
    updates = hp["updates_per_epoch"]
    epoch, step = checkpoint["epoch"] + 1, checkpoint["global_step"]
    if updates != 384 or step != epoch * updates:
        raise ValueError("Only complete epochs with 384 optimizer updates are supported")
    counts = checkpoint["sparse_attention_optimizer_steps"]
    if counts != dict(attempted=step, successful=step):
        raise ValueError("Unexpected skipped/invalid optimizer updates")
    if float(checkpoint["state_dict"]["net.decoder_level1.2.attn.sparse_progress"]) != 1.:
        raise ValueError("Sparse migration must already be complete")
    if len(checkpoint["optimizer_states"]) != 1 or len(checkpoint["lr_schedulers"]) != 1:
        raise ValueError("Expected one AdamW optimizer and scheduler")
    scheduler = checkpoint["lr_schedulers"][0]
    if scheduler["last_epoch"] != step:
        raise ValueError("Scheduler/global-step mismatch")
    peaks = dict(frequency_shared=hp["learning_rate"], new_modules=hp["new_module_learning_rate"],
                 main_backbone=hp["cart_backbone_learning_rate"])
    groups = checkpoint["optimizer_states"][0]["param_groups"]
    if [g["name"] for g in groups] != list(peaks):
        raise ValueError("AdamW group layout changed")
    if not checkpoint["optimizer_states"][0]["state"]:
        raise ValueError("Missing AdamW moments")
    factors = {}
    for i, group in enumerate(groups):
        peak = peaks[group["name"]]
        if not math.isclose(group["initial_lr"], peak) or not math.isclose(scheduler["base_lrs"][i], peak):
            raise ValueError("Unexpected peak learning rate")
        factors[group["name"]] = group["lr"] / peak
        if not math.isfinite(factors[group["name"]]) or not 0 < factors[group["name"]] <= 1:
            raise ValueError("Invalid initial recovery LR")
    recovery = dict(version=1, source_path=str(source_path), source_sha256=source_sha,
        source_study_fingerprint=hp["study_fingerprint"], implementation_sha256=implementation_sha,
        start_epoch=epoch, start_step=step, extra_epochs=extra_epochs,
        warmup_updates=updates, peak_lrs=peaks, start_factors=factors,
        optimizer_state="preserved", sparse_progress="kept_at_one", schedule=SCHEDULE)
    # Share tensor storage but copy all mutable metadata. No tensor is modified.
    result = dict(checkpoint)
    result["hyper_parameters"] = copy.deepcopy(hp)
    result["hyper_parameters"].update(max_epochs=epoch + extra_epochs,
        lr_schedule=SCHEDULE, lr_recovery=recovery, study_fingerprint=protocol_digest(recovery))
    # Old callback paths/scores must not delete or monitor files from stage one.
    # Stage-one best remains preserved, independently of stage-two best.
    result["callbacks"] = {}
    return result


def command(checkpoint, resume, run_name):
    hp = checkpoint["hyper_parameters"]
    args = original.parser().parse_args([])
    args.epochs = hp["max_epochs"]
    args.lr, args.backbone_lr = hp["learning_rate"], hp["cart_backbone_learning_rate"]
    args.new_module_lr = hp["new_module_learning_rate"]
    args.sampling_strategy, args.precision = hp["sampling_strategy"], hp["training_precision"]
    args.init_official = Path(hp["reference_backbone"])
    for key in ("warmup_updates", "sparse_warmup_updates", "lr_start_factor", "lr_min_factor",
                "study_fingerprint", "source_sha256", "training_data_sha256", "official_sha256"):
        setattr(args, key, hp[key])
    result = original.train_command(args, dict(arm="tksa", run_name=run_name), resume=True)
    result[result.index("experiments.sparse_attention.train")] = "experiments.sparse_attention_recovery.train"
    result[result.index("--resume") + 1] = str(resume)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--tag", default="sparse-attention-recovery-v1-b2")
    parser.add_argument("--extra-epochs", type=int, default=5)
    parser.add_argument("--prepare-only", action="store_true", help="Save transition checkpoint; do NOT train")
    parser.add_argument("--dry-run", action="store_true", help="Read/check/print only; no files or training")
    args = parser.parse_args()
    if not args.tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in args.tag):
        raise ValueError("Unsafe tag")
    run_name = f"{args.tag}-tksa-{args.extra_epochs}-seed20261013"
    output = ROOT / "experiment_results/sparse_attention_recovery" / args.tag
    directory = ROOT / "experiment_checkpoints" / run_name

    def work():
        manifest_path = output / "transition.json"
        prepared_path = directory / "transition.ckpt"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if (manifest["extra_epochs"] != args.extra_epochs or manifest["source_path"] != str(args.source.resolve())
                    or manifest["implementation_sha256"] != implementation_digest()):
                raise RuntimeError("Existing transition configuration changed; use its original command")
            if not prepared_path.exists() or file_digest(prepared_path) != manifest["prepared_sha256"]:
                raise RuntimeError("Prepared transition checkpoint changed/missing")
            resume = directory / "last.ckpt"
            if not resume.exists():
                resume = prepared_path
            payload = torch.load(resume, map_location="cpu", weights_only=False, mmap=True)
            recovery = validate_checkpoint(payload)
            if any(manifest.get(key) != value for key, value in recovery.items()):
                raise RuntimeError("Resume checkpoint does not belong to this transition")
            if payload["hyper_parameters"]["study_fingerprint"] != protocol_digest(recovery):
                raise RuntimeError("Recovery recipe fingerprint changed")
        else:
            if directory.exists():
                raise RuntimeError("Checkpoint directory exists without transition manifest; inspect before retry")
            before = args.source.stat()
            checkpoint = torch.load(args.source, map_location="cpu", weights_only=False, mmap=True)
            hp = checkpoint["hyper_parameters"]
            if hp["source_sha256"] != source_digest() or hp["training_data_sha256"] != training_data_digest():
                raise RuntimeError("Source/data fingerprint mismatch")
            if file_digest(hp["reference_backbone"]) != hp["official_sha256"]:
                raise RuntimeError("Official reference changed")
            payload = prepare_payload(checkpoint, source_path=args.source.resolve(),
                source_sha=file_digest(args.source), extra_epochs=args.extra_epochs,
                implementation_sha=implementation_digest())
            after = args.source.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise RuntimeError("Source was being written; retry after stopping original training")
            validate_checkpoint(payload)
            resume = prepared_path
            if not args.dry_run:
                directory.mkdir(parents=True, exist_ok=False)
                temporary = directory / "transition.tmp"
                torch.save(payload, temporary)
                temporary.replace(prepared_path)
                manifest = dict(payload["hyper_parameters"]["lr_recovery"], run_name=run_name,
                    prepared_checkpoint=str(prepared_path), prepared_sha256=file_digest(prepared_path))
                atomic_json(manifest_path, manifest)
        recovery = payload["hyper_parameters"]["lr_recovery"]
        print(json.dumps(dict(resume=str(resume), completed_epochs=payload["epoch"] + 1,
            finish_at_epoch=payload["hyper_parameters"]["max_epochs"], recovery=recovery), indent=2))
        argv = command(payload, resume, run_name)
        print(shlex.join(argv), flush=True)
        if payload["epoch"] + 1 >= payload["hyper_parameters"]["max_epochs"]:
            print("Recovery window already complete. No training launched.")
            return
        if args.dry_run or args.prepare_only:
            print("No training launched.")
            return
        ensure_gpu_idle()
        del payload
        subprocess.run(argv, cwd=ROOT, check=True)

    if args.dry_run:
        work()
    else:
        output.mkdir(parents=True, exist_ok=True)
        with (output / "recovery.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            work()


if __name__ == "__main__":
    main()
