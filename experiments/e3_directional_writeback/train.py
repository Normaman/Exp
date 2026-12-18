"""Train the E3 skip writer with frozen AFEM and HINT feature providers."""

import argparse
import json
from pathlib import Path
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
import torch

from experiments.afr_fre.train import StudyExperiment as ReportingBase, EpochSampler
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import identity
from experiments.cross_band_kernel.run import verify_recipe
from experiments.cross_band_kernel.train import StudyData
from experiments.fmr_fre_v2.structure_metrics import fixed_regions, region_metrics
from experiments.hint_stage_encoder.train import StructureReferenceCache
from train_experiment import CompactCheckpointResume, batch_ssim, load_model_weights, make_latest_checkpoint
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest
from . import PREFIX
from .model import AdaIR
from .run import ROOT, directories


class Experiment(ReportingBase):
    def __init__(self, cfg):
        pl.LightningModule.__init__(self)
        self.cfg = cfg
        self.save_hyperparameters(dict(cfg=cfg, model_variant="cart_ablation_" + PREFIX + cfg["arm"]))
        state = load_model_weights(Path(cfg["init_ckpt"]))
        torch.manual_seed(cfg["seed"])
        self.net = AdaIR(configuration=PREFIX + cfg["arm"], source=state,
                         candidate=load_model_weights(Path(cfg["candidate_ckpt"])))
        reference = Source().eval().requires_grad_(False)
        reference.load_state_dict(state, strict=True)
        object.__setattr__(self, "_reference", reference)
        self.results, self.checkpoints = directories(cfg)
        self.history_path = self.results / "history.json"
        self.history = json.loads(self.history_path.read_text()) if self.history_path.exists() else []
        self.epoch_started = time.monotonic()
        self._gradient_checked = False

    def configure_optimizers(self):
        return torch.optim.AdamW(
            [dict(params=self.net.writer.parameters(), name="e3_skip_writer")],
            lr=self.cfg["new_lr"],
        )

    def on_fit_start(self):
        trainable = {k: p.numel() for k, p in self.net.named_parameters() if p.requires_grad}
        if not trainable or not all(k.startswith("writer.") for k in trainable):
            raise RuntimeError("Only the E3 skip writer may be optimized")
        report = dict(total=sum(p.numel() for p in self.net.parameters()),
                      trainable=sum(trainable.values()), names=list(trainable),
                      source_sha256=self.cfg["source_sha256"], candidate_sha256=self.cfg["candidate_sha256"])
        atomic_json(self.results / "initialization_load.json", report)
        print("TRAINABILITY " + json.dumps(report), flush=True)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["e3_writeback_recipe_sha256"] = identity(self.cfg)

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("e3_writeback_recipe_sha256") != identity(self.cfg):
            raise RuntimeError("Changed E3 write-back recipe")

    def on_train_start(self):
        data = self.trainer.datamodule
        actual = getattr(data.sampler, "last_iterator_epoch", data.start_epoch)
        if int(self.current_epoch) != data.start_epoch or actual != data.start_epoch:
            raise RuntimeError("Wrong sampling epoch after initialization or resume")

    def on_train_epoch_start(self):
        self.net.writer.collect = False
        self.epoch_started = time.monotonic()
        print(f"E3 {self.cfg['arm']} epoch {self.current_epoch + 1}/{self.cfg['epochs']}, "
              f"writer LR {self.cfg['new_lr']:g}", flush=True)

    def on_after_backward(self):
        if self._gradient_checked:
            return
        record = {}
        for name, p in self.net.writer.named_parameters():
            if p.grad is None or not bool(torch.isfinite(p.grad).all()):
                raise RuntimeError(f"Invalid writer gradient: {name}")
            record[name] = float(p.grad.float().norm())
        if record["output.weight"] == 0:
            raise RuntimeError("Zero output weight gradient; the E3 correction cannot learn")
        atomic_json(self.results / "first_backward.json", record)
        self._gradient_checked = True

    def on_validation_epoch_start(self):
        if not hasattr(self, "reference_cache"):
            protocol = {
                **{k: self.cfg[k] for k in ("source_sha256", "seed", "patch_size", "train_root",
                                            "lists_sha256", "code_sha256")},
                "precision": "FP32_no_TF32", "structure_schema": 2,
                "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "device": torch.cuda.get_device_name(self.device),
            }
            self.reference_cache = StructureReferenceCache(self.results.parent / "reference_cache", protocol)
        super().on_validation_epoch_start()
        self.net.writer.collect = True

    def validation_step(self, batch, batch_idx):
        metadata, image, target = batch
        task, content = int(metadata[1][0]), metadata[2][0]
        name = TASK_NAMES[task]
        need_regions = task in (1, 3)

        def score(output):
            out = output.float().clamp(0, 1)
            mse = (out - target.float()).square().mean().clamp_min(1e-12)
            return out, float(-10 * mse.log10()), float(batch_ssim(out, target.float())[0])

        baseline = self.reference_cache.get(task, content)
        with torch.autocast(device_type=image.device.type, enabled=False):
            if need_regions:
                masks, clean_gradient = fixed_regions(image, target)
            if baseline is None:
                self._reference.to(self.device)
                ref, bp, bs = score(self._reference(image.float()))
                baseline = dict(psnr=bp, ssim=bs)
                if need_regions:
                    baseline["regions"] = region_metrics(ref, target, masks, clean_gradient)
                self.reference_cache.put(task, content, baseline)
                self.cache_misses += 1
            else:
                self.cache_hits += 1
            prediction, psnr, ssim = score(self.net(image.float()))
            if self.trainer.sanity_checking and abs(psnr - baseline["psnr"]) > 1e-5:
                raise RuntimeError("Nonzero initial PSNR difference from AFEM")
            row = self.statistics[task]
            for key, value in dict(count=1, psnr=psnr, ssim=ssim,
                                   base_psnr=baseline["psnr"], base_ssim=baseline["ssim"]).items():
                row[key] += value
            for key, value in self.net.adapter_diagnostics().items():
                self.mechanism[key].append(float(value))
            if need_regions:
                native = region_metrics(prediction, target, masks, clean_gradient)
                for key, value in native.items():
                    self.mechanism[f"{name}_{key}"].append(value)
                    self.mechanism[f"{name}_delta_{key}"].append(value - baseline["regions"][key])
            if (need_regions and row["count"] <= 4 and not self.trainer.sanity_checking
                    and (self.current_epoch + 1) % 5 == 0):
                modes = ["bypass"]
                if self.cfg["arm"] == "directional":
                    modes += ["uniform", "direction_shuffle"]
                try:
                    for mode in modes:
                        self.net.set_intervention(mode)
                        altered, ap, _ = score(self.net(image.float()))
                        changed = region_metrics(altered, target, masks, clean_gradient)
                        self.interventions.append(dict(task=name, image=metadata[0][0], mode=mode,
                            delta_psnr=ap - psnr,
                            output_change_rms=float((altered - prediction).square().mean().sqrt()),
                            region_delta={key: value - native[key] for key, value in changed.items()}))
                finally:
                    self.net.set_intervention("native")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    verify_recipe(cfg)
    if file_digest(cfg["candidate_ckpt"]) != cfg["candidate_sha256"]:
        raise RuntimeError("HINT candidate checkpoint changed")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pl.seed_everything(cfg["seed"], workers=True)
    results, weights = directories(cfg)
    resume, start_epoch = None, 0
    if args.resume:
        resume = weights / "last.ckpt"
        saved = torch.load(resume, map_location="cpu", weights_only=False, mmap=True)
        start_epoch = int(saved["epoch"]) + 1
        if (saved.get("e3_writeback_recipe_sha256") != identity(cfg)
                or int(saved["global_step"]) != start_epoch * cfg["updates_per_epoch"]):
            raise RuntimeError("Resume requires a completed epoch with the same recipe")
        del saved
    elif weights.exists() and any(weights.iterdir()):
        raise RuntimeError("Existing checkpoint directory. Use --resume or a new tag.")
    experiment = Experiment(cfg)
    best = ModelCheckpoint(dirpath=weights, filename="best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}",
        monitor="val_macro_delta_psnr", mode="max", save_top_k=1,
        auto_insert_metric_name=False, save_on_train_epoch_end=False)
    callbacks = [EpochSampler(), best, make_latest_checkpoint(weights), TQDMProgressBar(refresh_rate=10)]
    if resume:
        callbacks.insert(0, CompactCheckpointResume(best))
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=cfg["epochs"], precision=cfg["precision"],
        accumulate_grad_batches=cfg["accumulate"],
        logger=CSVLogger(str(ROOT / "experiment_logs"), name=cfg["tag"] + "-" + cfg["arm"], version=0),
        callbacks=callbacks, num_sanity_val_steps=0 if resume else -1,
        deterministic="warn", benchmark=False, log_every_n_steps=25,
        enable_model_summary=False, default_root_dir=results)
    trainer.fit(experiment, datamodule=StudyData(cfg, start_epoch), ckpt_path=resume,
                weights_only=False if resume else None)
    if not trainer.interrupted and trainer.current_epoch >= cfg["epochs"]:
        atomic_json(results / "complete.json", dict(status="complete", epochs=cfg["epochs"],
            best=best.best_model_path, last=str(weights / "last.ckpt"), global_step=int(trainer.global_step)))


if __name__ == "__main__":
    main()
