"""Offline-only training entry: no teacher fitting, no automatic LR decay."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader

from experiments.coherent_band_recovery.training import datasets, PairedSampler, identity
from experiments.local_band_transfer_v2.cached_validation import ReferenceMetricCache
from net.model_original import AdaIR as OriginalAdaIR
from train_experiment import load_model_weights, batch_ssim, make_latest_checkpoint, CompactCheckpointResume
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR, optimizer_groups
from .run import ROOT, directories


class StudyData(pl.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage=None):
        if hasattr(self, "trainset"):
            return
        self.trainset, self.valset = datasets(self.cfg)
        self.sampler = PairedSampler(self.trainset.base.sample_ids, self.cfg["samples_per_epoch"], self.cfg["seed"])

    def loader(self, training):
        return DataLoader(self.trainset if training else self.valset,
            batch_size=self.cfg["batch_size"] if training else 1,
            sampler=self.sampler if training else None, shuffle=False, drop_last=training,
            num_workers=self.cfg["num_workers"], persistent_workers=self.cfg["num_workers"] > 0,
            pin_memory=True, generator=torch.Generator().manual_seed(self.cfg["seed"] + int(not training)))

    def train_dataloader(self):
        return self.loader(True)

    def val_dataloader(self):
        return self.loader(False)


class EpochSampler(Callback):
    def on_train_epoch_start(self, trainer, module):
        trainer.datamodule.sampler.set_epoch(trainer.current_epoch)


class StudyExperiment(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters(dict(cfg=cfg, model_variant="cart_ablation_afr_fre_" + cfg["arm"]))
        self.cfg = cfg
        # Same official tensors and same new-module seed for each ablation.
        state = load_model_weights(Path(cfg["init_ckpt"]))
        torch.manual_seed(cfg["seed"])
        self.net = AdaIR(configuration="afr_fre_" + cfg["arm"])
        mismatch = self.net.load_state_dict(state, strict=False)
        allowed = ("fre1.", "fre2.", "fre3.", "_afr_fre_")
        if mismatch.unexpected_keys or any(not k.startswith(allowed) for k in mismatch.missing_keys):
            raise RuntimeError("Official initialization mismatch")
        reference = OriginalAdaIR()
        reference.load_state_dict(state, strict=True)
        reference.eval().requires_grad_(False)
        object.__setattr__(self, "_reference", reference)
        self.results, self.checkpoints = directories(cfg)
        self.history_path = self.results / "history.json"
        self.history = json.loads(self.history_path.read_text()) if self.history_path.exists() else []
        self._gradient_checked = False
        self.epoch_started = time.monotonic()
        groups = optimizer_groups(self.net, cfg["backbone_lr"], cfg["new_lr"])
        self.trainability = {g["name"]: dict(parameters=sum(p.numel() for p in g["params"]), lr=g["lr"]) for g in groups}

    def forward(self, image):
        return self.net(image)

    def configure_optimizers(self):
        return torch.optim.AdamW(optimizer_groups(self.net, self.cfg["backbone_lr"], self.cfg["new_lr"]),
                                 betas=(.9, .999), eps=1e-8, weight_decay=.01)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["afr_fre_recipe_sha256"] = identity(self.cfg)

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("afr_fre_recipe_sha256") != identity(self.cfg):
            raise RuntimeError("Wrong AFR arm/recipe; refusing changed-configuration resume")

    def on_fit_start(self):
        print("TRAINABILITY: " + json.dumps(self.trainability), flush=True)
        print(f"Discarded {len(self.net.discarded_official_fre_keys)} original Fre tensors. "
              "All remaining backbone weights loaded; initialization is NOT original-output equivalent.", flush=True)
        atomic_json(self.results / "initialization_load.json", dict(trainability=self.trainability,
            discarded_original_fre_keys=self.net.discarded_official_fre_keys,
            transferred_original_output_scales=self.net.transferred_output_scale_keys,
            new_parameters=[n for n, _ in self.net.named_parameters() if n.startswith(("fre1.", "fre2.", "fre3."))
                            and not n.endswith((".skip_scale", ".change_scale"))]))

    def on_train_epoch_start(self):
        self.epoch_started = time.monotonic()
        print(f"AFR_FRE_{self.cfg['arm'].upper()} epoch {self.current_epoch + 1}/{self.cfg['epochs']}; "
              f"LRs={[(g['name'], g['lr']) for g in self.trainer.optimizers[0].param_groups]}", flush=True)

    def training_step(self, batch, batch_idx):
        _, image, target = batch
        loss = (self.net(image).float() - target.float()).abs().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite L1; training stopped")
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=image.shape[0])
        return loss

    def on_after_backward(self):
        if self._gradient_checked:
            return
        record = {}
        for name, parameter in self.net.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Missing/nonfinite gradient: {name}")
        for level in (1, 2, 3):
            fre = getattr(self.net, f"fre{level}")
            checks = {"output": fre.output.weight}
            if fre.afrm is not None:
                checks["mix"] = fre.afrm.mix.weight
            if fre.scb is not None:
                checks["encoder_qkv"] = fre.scb.qkv.weight
                checks["encoder_projection"] = fre.scb.outputs[0].weight
            for name, parameter in checks.items():
                norm = float(parameter.grad.float().norm())
                if not math.isfinite(norm) or norm <= 0:
                    raise RuntimeError(f"Dead recovery path: fre{level}.{name}")
                record[f"fre{level}.{name}"] = norm
        atomic_json(self.results / "first_backward.json", record)
        print("FIRST BACKWARD: " + json.dumps(record), flush=True)
        self._gradient_checked = True

    def on_validation_epoch_start(self):
        self.statistics = defaultdict(lambda: dict(count=0, psnr=0., ssim=0., base_psnr=0., base_ssim=0.))
        self.mechanism, self.interventions = defaultdict(list), []
        self.cache_hits = self.cache_misses = 0
        if not hasattr(self, "reference_cache"):
            protocol = dict(source_sha256=self.cfg["source_sha256"], seed=self.cfg["seed"],
                patch=self.cfg["patch_size"], train_root=self.cfg["train_root"], lists_sha256=self.cfg["lists_sha256"],
                code_sha256=self.cfg["code_sha256"], precision="FP32_no_TF32", torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu")
            self.reference_cache = ReferenceMetricCache(self.results.parent / "reference_cache", protocol)

    def validation_step(self, batch, batch_idx):
        metadata, image, target = batch
        task, content = int(metadata[1][0]), metadata[2][0]
        baseline = self.reference_cache.get(task, content)
        with torch.autocast(device_type=self.device.type, enabled=False):
            if baseline is None:
                self._reference.to(self.device)
                base = self._reference(image.float()).clamp(0, 1)
                mse = (base - target.float()).square().mean().clamp_min(1e-12)
                baseline = dict(psnr=float(-10 * mse.log10()), ssim=float(batch_ssim(base, target.float())[0]))
                self.reference_cache.put(task, content, baseline)
                self.cache_misses += 1
            else:
                self.cache_hits += 1
            prediction = self.net(image.float()).clamp(0, 1)
            mse = (prediction - target.float()).square().mean().clamp_min(1e-12)
            psnr, ssim = float(-10 * mse.log10()), float(batch_ssim(prediction, target.float())[0])
        if not all(math.isfinite(v) for v in (psnr, ssim)):
            raise RuntimeError("Nonfinite validation metric")
        row = self.statistics[task]
        for k, v in dict(count=1, psnr=psnr, ssim=ssim, base_psnr=baseline["psnr"], base_ssim=baseline["ssim"]).items():
            row[k] += v
        for key, value in self.net.adapter_diagnostics().items():
            self.mechanism[key].append(float(value))
        if not self.trainer.sanity_checking and (self.current_epoch + 1) % 5 == 0 and task in (1, 3) and row["count"] <= 2:
            modes = []
            if self.cfg["arm"] in ("afrm", "full"):
                modes += ["no_recombination", "shuffle_mix"]
            if self.cfg["arm"] in ("scb", "full"):
                modes += ["no_compensation", "shuffle_encoder"]
            try:
                with torch.autocast(device_type=self.device.type, enabled=False):
                    for mode in modes:
                        self.net.set_intervention(mode)
                        altered = self.net(image.float()).clamp(0, 1)
                        mse = (altered - target.float()).square().mean().clamp_min(1e-12)
                        self.interventions.append(dict(task=TASK_NAMES[task], image=metadata[0][0], mode=mode,
                            delta_psnr=float(-10 * mse.log10()) - psnr,
                            output_change_rms=float((altered - prediction).square().mean().sqrt())))
            finally:
                self.net.set_intervention("native")

    def on_validation_epoch_end(self):
        if set(self.statistics) != {1, 3, 4, 5, 6}:
            raise RuntimeError("Validation must include all five tasks")
        tasks = {}
        for task, record in self.statistics.items():
            count = record["count"]
            row = {k: v / count for k, v in record.items() if k != "count"}
            row.update(count=count, delta_psnr=row["psnr"] - row["base_psnr"], delta_ssim=row["ssim"] - row["base_ssim"])
            tasks[TASK_NAMES[task]] = row
            for key in ("psnr", "ssim", "delta_psnr", "delta_ssim"):
                self.log(f"val_{key}_{TASK_NAMES[task]}", row[key], on_epoch=True)
        macro = sum(r["delta_psnr"] for r in tasks.values()) / 5
        self.log("val_macro_delta_psnr", macro, on_epoch=True, prog_bar=True)
        entry = dict(phase_epoch=self.current_epoch + 1, global_step=int(self.global_step), tasks=tasks,
            macro_delta_psnr=macro, mechanism={k: sum(v) / len(v) for k, v in self.mechanism.items()},
            interventions=self.interventions, reference_cache=dict(hits=self.cache_hits, misses=self.cache_misses))
        if self.trainer.sanity_checking:
            entry.update(phase_epoch=0, kind="initial_output_audit_NO_optimizer_updates")
            atomic_json(self.results / "initial_metrics.json", entry)
        else:
            entry.update(lr={g["name"]: g["lr"] for g in self.trainer.optimizers[0].param_groups},
                         elapsed_epoch_seconds=time.monotonic() - self.epoch_started)
            self.history = [r for r in self.history if r["phase_epoch"] < entry["phase_epoch"]] + [entry]
            atomic_json(self.history_path, self.history)
            if entry["phase_epoch"] % 5 == 0:
                recent, previous = self.history[-5:], self.history[-10:-5]
                report = {task: dict(recent_mean_psnr=sum(r["tasks"][task]["psnr"] for r in recent) / len(recent)) for task in tasks}
                if len(previous) == 5:
                    for task in tasks:
                        earlier = sum(r["tasks"][task]["psnr"] for r in previous) / 5
                        report[task].update(previous_mean_psnr=earlier, change=report[task]["recent_mean_psnr"] - earlier)
                atomic_json(self.results / "five_epoch_report.json", report)
                print("FIVE-EPOCH REPORT (informational only): " + json.dumps(report), flush=True)
        self.reference_cache.flush()
        self._reference.cpu()
        print("INITIAL VALIDATION " if self.trainer.sanity_checking else "VALIDATION ", json.dumps(entry), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    for name, digest in cfg["code_sha256"].items():
        if file_digest(ROOT / name) != digest:
            raise RuntimeError(f"Implementation changed: {name}")
    if file_digest(cfg["init_ckpt"]) != cfg["source_sha256"]:
        raise RuntimeError("Official source changed")
    for name, digest in cfg["lists_sha256"].items():
        if file_digest(Path(cfg["lists_root"]) / name) != digest:
            raise RuntimeError("Data lists changed")
    if not torch.cuda.is_available():
        raise RuntimeError("Offline training requires CUDA; use verify/preflight for CPU checks")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pl.seed_everything(cfg["seed"], workers=True)
    results, checkpoints = directories(cfg)
    if not args.resume and checkpoints.exists() and any(checkpoints.iterdir()):
        raise RuntimeError("Existing weights; refusing overwrite")
    resume = checkpoints / "last.ckpt" if args.resume else None
    if resume is not None and not resume.is_file():
        raise FileNotFoundError(resume)
    module = StudyExperiment(cfg)
    best = ModelCheckpoint(dirpath=checkpoints, filename="best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}",
        monitor="val_macro_delta_psnr", mode="max", save_top_k=1, auto_insert_metric_name=False, save_on_train_epoch_end=False)
    callbacks = [EpochSampler(), best, make_latest_checkpoint(checkpoints)]
    if args.resume:
        callbacks.insert(0, CompactCheckpointResume(best))
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=cfg["epochs"], precision=cfg["precision"],
        accumulate_grad_batches=cfg["accumulate"], logger=CSVLogger(str(ROOT / "experiment_logs"), name=cfg["tag"] + "-" + cfg["arm"], version=0),
        callbacks=callbacks, num_sanity_val_steps=0 if args.resume else -1, deterministic="warn", benchmark=False,
        check_val_every_n_epoch=1, log_every_n_steps=25, enable_model_summary=False, default_root_dir=results)
    trainer.fit(module, datamodule=StudyData(cfg), ckpt_path=str(resume) if resume is not None else None,
                weights_only=False if resume is not None else None)
    if not trainer.interrupted and trainer.current_epoch >= cfg["epochs"]:
        atomic_json(results / "complete.json", dict(status="complete", epochs=cfg["epochs"],
            best=best.best_model_path, last=str(checkpoints / "last.ckpt"), global_step=int(trainer.global_step)))


if __name__ == "__main__":
    main()
