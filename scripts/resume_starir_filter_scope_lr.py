#!/usr/bin/env python3
"""Fork a completed-epoch StarIR scope checkpoint and resume with a new LR.

The original run/checkpoints are never modified. AdamW moments and the native
Lightning loop/scheduler state are retained; only the requested LR groups are
overridden. A separate tag/log/checkpoint directory is created.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader

from experiments.starir_filter_scope.runtime import ROOT as PROJECT_ROOT, check, ensure_idle, seal
from experiments.starir_filter_scope.train import Experiment, checkpoint_callbacks
from experiments.starir_local_frequency.data import datasets
from utils.evaluation_progress import atomic_json


class OverrideLearningRates(Callback):
    def __init__(self, rates):
        self.rates = rates

    def on_train_start(self, trainer, pl_module):
        optimizers = trainer.optimizers
        if len(optimizers) != 1:
            raise RuntimeError(f"Expected one optimizer, got {len(optimizers)}")
        optimizer = optimizers[0]
        by_name = {group.get("group_name"): group for group in optimizer.param_groups}
        if set(by_name) != set(self.rates):
            raise RuntimeError(f"Optimizer groups differ: {sorted(by_name)}")
        for name, rate in self.rates.items():
            by_name[name]["lr"] = rate
            by_name[name]["initial_lr"] = rate
        schedulers = trainer.lr_scheduler_configs
        if len(schedulers) != 1:
            raise RuntimeError(f"Expected one LR scheduler, got {len(schedulers)}")
        scheduler = schedulers[0].scheduler
        ordered_rates = [group["lr"] for group in optimizer.param_groups]
        scheduler.base_lrs = ordered_rates
        scheduler._last_lr = ordered_rates
        print("LR override applied after native checkpoint restore:", self.rates, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="starir-scope-v1")
    p.add_argument("--arm", choices=("six", "decoder", "joint_shared", "joint"), default="decoder")
    p.add_argument("--checkpoint", choices=("last", "best"), default="last")
    p.add_argument("--new-lr", type=float, default=3e-4,
                   help="Conditional-filter LR; default is 3x the original 1e-4")
    p.add_argument("--backbone-lr", type=float, default=None,
                   help="Optional backbone LR; defaults to the source run's value")
    p.add_argument("--branch-tag", default=None,
                   help="New isolated run tag; defaults to <tag>-<arm>-filterlr3x")
    return p.parse_args()


def main():
    args = parse_args()
    if args.new_lr <= 0 or (args.backbone_lr is not None and args.backbone_lr <= 0):
        raise ValueError("Learning rates must be positive")
    ensure_idle()

    source_dir = PROJECT_ROOT / "experiment_results/starir_filter_scope" / args.tag / args.arm
    source_cfg_path = source_dir / "configuration.json"
    source_cfg = json.loads(source_cfg_path.read_text())
    check(source_cfg)
    if source_cfg["arm"] != args.arm:
        raise RuntimeError("Source arm does not match --arm")

    source_ckpt_dir = Path(source_cfg["checkpoint_dir"])
    if args.checkpoint == "last":
        source_ckpt = source_ckpt_dir / "last.ckpt"
    else:
        candidates = list(source_ckpt_dir.glob("best-*.ckpt"))
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one best checkpoint, found {len(candidates)}")
        source_ckpt = candidates[0]
    if not source_ckpt.is_file():
        raise FileNotFoundError(source_ckpt)

    payload = torch.load(source_ckpt, map_location="cpu", weights_only=False, mmap=True)
    old_hparams = payload.get("hyper_parameters", {})
    if old_hparams.get("configuration") != source_cfg:
        raise RuntimeError("Checkpoint recipe differs from source configuration")
    completed_epoch = int(payload["epoch"])
    if completed_epoch + 1 >= int(source_cfg["epochs"]):
        raise RuntimeError("Source checkpoint has already reached the configured epoch limit")

    branch_tag = args.branch_tag or f"{args.tag}-{args.arm}-filterlr3x"
    cfg = dict(source_cfg)
    cfg.pop("fingerprint", None)
    cfg["tag"] = branch_tag
    cfg["new_lr"] = float(args.new_lr)
    if args.backbone_lr is not None:
        cfg["lr"] = float(args.backbone_lr)
    cfg["result_dir"] = str(PROJECT_ROOT / "experiment_results/starir_filter_scope" / branch_tag / args.arm)
    cfg["checkpoint_dir"] = str(PROJECT_ROOT / "experiment_checkpoints" / f"{branch_tag}-{args.arm}-seed{cfg['seed']}")
    cfg["log_dir"] = str(PROJECT_ROOT / "experiment_logs" / f"{branch_tag}-{args.arm}-seed{cfg['seed']}")
    cfg["initialization"] = "native epoch-boundary continuation; model, AdamW moments and scheduler restored"
    cfg["continuation"] = {
        "source_checkpoint": str(source_ckpt),
        "completed_epoch_index": completed_epoch,
        "completed_epochs": completed_epoch + 1,
        "optimizer_state": "restored; only requested LR groups overridden",
        "training_budget": "same absolute max_epochs as source; continue remaining epochs",
    }
    cfg = seal(cfg)
    new_result = Path(cfg["result_dir"])
    new_checkpoint_dir = Path(cfg["checkpoint_dir"])
    new_log_dir = Path(cfg["log_dir"])
    for path in (new_result, new_checkpoint_dir, new_log_dir):
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f"Refusing to reuse non-empty branch path: {path}")
    new_result.mkdir(parents=True, exist_ok=True)
    new_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    new_log_dir.mkdir(parents=True, exist_ok=True)

    # Detach checkpoint callback history so the new ModelCheckpoint callbacks
    # cannot prune or overwrite files in the source run's checkpoint folder.
    payload["hyper_parameters"] = dict(old_hparams, configuration=cfg)
    payload["callbacks"] = {}
    resume_ckpt = new_checkpoint_dir / "resume-seed.ckpt"
    torch.save(payload, resume_ckpt)
    del payload
    atomic_json(new_result / "configuration.json", cfg)
    atomic_json(new_result / "continuation.json", {
        "source_checkpoint": str(source_ckpt), "resume_checkpoint": str(resume_ckpt),
        "completed_epoch_index": completed_epoch, "new_lr": cfg["new_lr"],
        "backbone_lr": cfg["lr"], "source_preserved": True,
    })

    start_epoch = completed_epoch + 1
    train, crops, full, indices = datasets(cfg, start_epoch)
    generator = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(train, batch_size=cfg["batch_size"], sampler=train.sampler,
        num_workers=cfg["workers"], pin_memory=True, persistent_workers=cfg["workers"] > 0,
        drop_last=True, generator=generator)
    validation = DataLoader(crops, batch_size=1, shuffle=False, num_workers=cfg["workers"], pin_memory=True)

    pl.seed_everything(cfg["seed"], workers=True)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = Experiment(cfg)
    model.full_dataset, model.full_indices = full, indices
    best, rolling = checkpoint_callbacks(new_checkpoint_dir)
    rates = {"backbone": cfg["lr"], "conditional_filter": cfg["new_lr"]}
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=cfg["epochs"], precision=cfg["precision"],
        accumulate_grad_batches=cfg["accumulation"], gradient_clip_val=1., num_sanity_val_steps=0,
        logger=CSVLogger(cfg["log_dir"], name="", version="version_0"),
        callbacks=[OverrideLearningRates(rates), best, rolling], log_every_n_steps=25,
        deterministic="warn")
    trainer.fit(model, loader, validation, ckpt_path=str(resume_ckpt))
    atomic_json(new_checkpoint_dir / "training_complete.json", {
        "epochs": cfg["epochs"], "global_step": trainer.global_step,
        "fingerprint": cfg["fingerprint"], "last": str(new_checkpoint_dir / "last.ckpt"),
        "best": best.best_model_path, "source_preserved": True,
    })


if __name__ == "__main__":
    main()
