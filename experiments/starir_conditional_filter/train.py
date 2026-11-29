"""Offline-only StarModule filtering experiments; never run by inspection."""
import argparse
import json
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from evaluate_experiment import clean_state_dict
from experiments.starir_local_frequency.data import datasets
from experiments.starir_local_frequency.train import Experiment as ValidationExperiment, SelectedCheckpoint
from utils.evaluation_progress import atomic_json
from .model import StarIR
from .runtime import check


class Experiment(ValidationExperiment):
    """Reuse unchanged crop/full-image validation and five-epoch reports only."""

    def __init__(self, cfg):
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(dict(configuration=cfg, model_variant="starir_cf_" + cfg["arm"]))
        self.cfg = cfg
        self.net = StarIR(cfg["arm"], groups=cfg["groups"], hidden=cfg["hidden"], response_limit=cfg["response_limit"])
        self.full_dataset = None
        self.full_indices = []
        self.selection_ready = False

    def configure_optimizers(self):
        original, added = [], []
        for name, parameter in self.net.named_parameters():
            (added if self.net.is_new_parameter(name) else original).append(parameter)
        groups = [dict(params=original, lr=self.cfg["lr"], group_name="backbone")]
        if added:
            groups.append(dict(params=added, lr=self.cfg["new_lr"], group_name="conditional_filter"))
        optimizer = torch.optim.AdamW(groups, betas=(.9, .999), weight_decay=0.)
        warmup = self.cfg["warmup_updates"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / max(warmup, 1), 1.))
        return dict(optimizer=optimizer, lr_scheduler=dict(scheduler=scheduler, interval="step"))

    def on_train_epoch_start(self):
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)
        print(f'StarIR conditional-filter {self.cfg["arm"]}: epoch {self.current_epoch+1}/{self.cfg["epochs"]}; '
              f'{len(self.net.conditional_modules())} modified StarModules; all weights trainable; '
              'five families20%; sigma25; constant peak LRs; no automatic stop/decay', flush=True)

    def training_step(self, batch, batch_idx):
        _, image, target = batch
        collect = self.global_step % 100 == 0
        for module in self.net.conditional_modules():
            module.collect_diagnostics = collect
        prediction = self.net(image)
        pixel = F.l1_loss(prediction.float(), target.float())
        fft = pixel * 0
        if self.cfg["fft_weight"]:
            with torch.autocast(device_type=prediction.device.type, enabled=False):
                a = torch.view_as_real(torch.fft.fft2(prediction.float()))
                b = torch.view_as_real(torch.fft.fft2(target.float()))
                fft = F.l1_loss(a, b)
        loss = pixel + self.cfg["fft_weight"] * fft
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss; inspect checkpoint/data")
        for name, value in dict(pixel=pixel, fft=fft, total=loss).items():
            self.log("train_" + name, value, on_step=True, on_epoch=True,
                     batch_size=len(image), prog_bar=name == "total")
        for group in self.optimizers().param_groups:
            self.log("lr_" + group["group_name"], group["lr"], on_step=True)
        if collect:
            for name, value in self.net.diagnostics().items():
                self.log("filter_" + name, value, on_step=True, on_epoch=False)
        return loss


def checkpoint_callbacks(directory):
    common = dict(dirpath=str(directory), auto_insert_metric_name=False)
    best = SelectedCheckpoint(**common, filename="best-{epoch:03d}-{val_score:.4f}",
                              monitor="val_score", mode="max", save_top_k=1)
    # An actual unmonitored checkpoint save each epoch, not save_top_k=0 +
    # save_last=True (which this installed Lightning skips between epochs).
    last = ModelCheckpoint(**common, filename="last", monitor=None, save_top_k=1,
        save_last=False, every_n_epochs=1, save_on_train_epoch_end=True, enable_version_counter=False)
    return best, last


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--configuration", type=Path, required=True)
    cfg = json.loads(p.parse_args().configuration.read_text())
    check(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("Formal training requires CUDA; CPU tests do not enter main")
    pl.seed_everything(cfg["seed"], workers=True)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    directory = Path(cfg["checkpoint_dir"])
    last = directory / "last.ckpt"
    start = 0
    if last.exists():
        payload = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
        if payload["hyper_parameters"]["configuration"] != cfg:
            raise RuntimeError("Native resume recipe differs")
        start = int(payload["epoch"]) + 1
        if start >= cfg["epochs"]:
            print("Requested training already complete")
            return
        del payload
    train, crops, full, indices = datasets(cfg, start)
    generator = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(train, batch_size=cfg["batch_size"], sampler=train.sampler,
        num_workers=cfg["workers"], pin_memory=True, persistent_workers=cfg["workers"] > 0,
        drop_last=True, generator=generator)
    validation = DataLoader(crops, batch_size=1, shuffle=False, num_workers=cfg["workers"], pin_memory=True)
    pl.seed_everything(cfg["seed"], workers=True)
    model = Experiment(cfg)
    model.full_dataset, model.full_indices = full, indices
    if not last.exists():
        payload = torch.load(cfg["init_starir"], map_location="cpu", weights_only=False, mmap=True)
        model.net.load_official(clean_state_dict(payload))
        del payload
        atomic_json(Path(cfg["result_dir"]) / "initialization.json", dict(
            source=cfg["init_starir"], source_sha256=cfg["init_sha256"],
            modified_modules=len(model.net.conditional_modules()),
            parameters=sum(p.numel() for p in model.net.parameters()),
            new_parameters=sum(p.numel() for n, p in model.net.named_parameters() if model.net.is_new_parameter(n)),
            response_initialization="exactly zero; effective filter equals official filter",
            no_fitting=True, no_RGB_auxiliary=True))
    best, rolling = checkpoint_callbacks(directory)
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=cfg["epochs"], precision=cfg["precision"],
        accumulate_grad_batches=cfg["accumulation"], gradient_clip_val=1., num_sanity_val_steps=0,
        logger=CSVLogger(cfg["log_dir"], name="", version="version_0"), callbacks=[best, rolling],
        log_every_n_steps=25, deterministic="warn")
    trainer.fit(model, loader, validation, ckpt_path=str(last) if last.exists() else None)
    atomic_json(directory / "training_complete.json", dict(epochs=cfg["epochs"], global_step=trainer.global_step,
        fingerprint=cfg["fingerprint"], last=str(last), best=best.best_model_path))


if __name__ == "__main__":
    main()
