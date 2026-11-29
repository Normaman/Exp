"""Offline skip-only AdaIR+AFEM comparisons. No task-specific auxiliary loss."""
import argparse
import json
from pathlib import Path
import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from evaluate_experiment import clean_state_dict
from train_experiment import make_latest_checkpoint
from experiments.adaptive_kernel.train import Experiment as BaseExperiment, FullImageBest
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from experiments.multiscale_tksa.data import FiveTaskDataset, TASK_IDS
from experiments.star_encoder.validation import fp32_evaluation, tensor_metrics
from experiments.invariant_encoder.metrics import region_errors
from experiments.training_reports import window_report, render
from net.model_frequency_expert_ablation import AdaIR as Official
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import AdaIR, PREFIX
from .runtime import ROOT, check, native_checkpoint, data_args, load_payload, hparams, MODEL_KEYS
from .validation import full_validation


def optimizer_groups(net, cfg):
    buckets = {k:[] for k in ("main_backbone", "frequency_shared", "new_modules", "skip_selectors")}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        key = ("skip_selectors" if net.is_skip_parameter(name) else
               "new_modules" if net.is_adapter_parameter(name) else
               "frequency_shared" if name.startswith(("fre1.", "fre2.", "fre3.")) else "main_backbone")
        buckets[key].append(p)
    rates = dict(main_backbone=cfg["backbone_lr"], frequency_shared=cfg["lr"],
                 new_modules=cfg["new_module_lr"], skip_selectors=cfg["skip_lr"])
    return [dict(params=v, name=k, lr=rates[k]) for k,v in buckets.items() if v]


class Experiment(BaseExperiment):
    def __init__(self, cfg, source_state=None):
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(hparams(cfg))
        self.net = AdaIR(configuration=PREFIX+cfg["arm"], source_state=source_state,
                         **{k:cfg[k] for k in MODEL_KEYS})
        self.cfg, self.selection_ready, self.successful_updates = cfg, False, 0
        self.initial_crop, self.validated_epoch = None, 0
        object.__setattr__(self, "_official", None)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(optimizer_groups(self.net, self.cfg), weight_decay=.01)
        optimizer.register_step_post_hook(self._record_step)
        return optimizer

    def on_train_batch_start(self, batch, batch_idx):
        self.net.set_migration_progress(min((self.successful_updates+1)/max(self.cfg["migration_updates"], 1), 1.))

    def on_train_epoch_start(self):
        self.selection_ready = False
        self.trainer.train_dataloader.sampler.set_epoch(self.cfg["source_epoch"]+self.current_epoch)
        print(f'AdaIR+AFEM skip {self.cfg["arm"]}: source AFEM epoch{self.cfg["source_afem_epoch"]}; '
              f'new epoch {self.current_epoch+1}/{self.cfg["epochs"]}; '
              'all active backbone unfrozen, five families20%, sigma25, L1 only, constant LR.', flush=True)

    def training_step(self, batch, batch_idx):
        collect = self.successful_updates % 100 == 0
        for module in self.net.skip_selectors.values():
            module.collect_diagnostics = collect
        loss = super().training_step(batch, batch_idx)
        if collect:
            for name, value in self.net.skip_diagnostics().items():
                self.log("skip_"+name, value, on_step=True, on_epoch=False)
        return loss

    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        values = [p.grad.detach().float().square().sum() for n,p in self.net.named_parameters()
                  if self.net.is_skip_parameter(n) and p.grad is not None]
        if values:
            self.log("skip_gradient_norm", torch.stack(values).sum().sqrt(), on_step=True)

    def validation_step(self, batch, batch_idx):
        meta, image, target = batch
        task = int(meta[1][0])
        audit = (not self.trainer.sanity_checking and self.cfg["arm"] != "control"
                 and self.net.migration_complete and (self.current_epoch+1) % 5 == 0
                 and batch_idx in self.audit_indices)
        for module in self.net.skip_selectors.values():
            module.collect_diagnostics = audit
        with fp32_evaluation(self.net):
            prediction = self.net(image.float()).float().clamp(0, 1)
            psnr, ssim = tensor_metrics(prediction, target)
            self.rows.append(dict(task=task, psnr=psnr, ssim=ssim))
            if task in (1, 3):
                for name, (total, count) in region_errors(prediction, target.float(), image.float(), task).items():
                    pair = self.regions.setdefault(TASK_NAMES[task]+"_"+name, [0., 0])
                    pair[0] += total
                    pair[1] += count
            if not audit:
                return
            self.interventions.append(dict(task=TASK_NAMES[task], image=str(meta[0][0]), mode="skip_statistics",
                **{k:float(v) for k,v in self.net.skip_diagnostics().items()}))
            for module in self.net.skip_selectors.values():
                module.collect_diagnostics = False
            try:
                for mode in ("bypass", "uniform", "shuffle"):
                    self.net.set_skip_audit_mode(mode)
                    changed = self.net(image.float()).float().clamp(0, 1)
                    score, _ = tensor_metrics(changed, target)
                    self.interventions.append(dict(task=TASK_NAMES[task], image=str(meta[0][0]), mode=mode,
                        delta_psnr=score-psnr, output_change_rms=float((changed-prediction).square().mean().sqrt())))
            finally:
                self.net.set_skip_audit_mode("native")

    def on_validation_epoch_end(self):
        root, epoch = Path(self.cfg["report_directory"]), self.current_epoch+1
        summary = {}
        for task in TASK_IDS:
            rows = [r for r in self.rows if r["task"] == task]
            if not rows:
                raise RuntimeError("Incomplete five-task validation")
            summary[TASK_NAMES[task]] = dict(psnr=sum(r["psnr"] for r in rows)/len(rows),
                ssim=sum(r["ssim"] for r in rows)/len(rows), count=len(rows))
        if self.trainer.sanity_checking:
            self.initial_crop = summary
        if self.initial_crop is None:
            raise RuntimeError("Missing original AFEM initialization crop metrics")
        deltas = {t:r["psnr"]-self.initial_crop[t]["psnr"] for t,r in summary.items()}
        deltas["denoise"] = deltas["denoise_25"]
        atomic_json(root / ("initial_validation.json" if self.trainer.sanity_checking else f"validation-{epoch:03d}.json"),
            dict(epoch=0 if self.trainer.sanity_checking else epoch, metrics=summary, deltas=deltas,
                 diagnostics={k:v[0]/v[1] for k,v in self.regions.items()}, migration_complete=self.net.migration_complete,
                 protocol="Fixed192 training-side holdout, delta vs SAME AFEM initialization; NOT test"))
        self.log_dict({"val_psnr_"+t:r["psnr"] for t,r in summary.items()}, on_epoch=True)
        print("Crop validation: "+json.dumps(summary), flush=True)
        if self.trainer.sanity_checking or epoch % self.cfg["full_validation_every"] == 0 or epoch == self.cfg["epochs"]:
            if self._official is None:
                reference = Official(configuration="original").eval().requires_grad_(False).to(self.device)
                reference.load_state_dict(clean_state_dict(load_payload(self.cfg["official_checkpoint"])))
                object.__setattr__(self, "_official", reference)
            full = full_validation(self.net, self._official, self.cfg)
            full.update(epoch=0 if self.trainer.sanity_checking else epoch, migration_complete=self.net.migration_complete)
            atomic_json(root / ("initial_full_validation.json" if self.trainer.sanity_checking else f"full-validation-{epoch:03d}.json"), full)
            if not self.trainer.sanity_checking:
                self.log("val_score", full["score"], on_epoch=True)
                self.selection_ready = self.net.migration_complete
            print("Full-image validation: "+json.dumps(dict(score=full["score"], delta_vs_AFEM=full["delta_vs_source"])), flush=True)
        if self.trainer.sanity_checking:
            return
        self.validated_epoch = epoch
        if epoch % 5 == 0:
            history = {int(p.stem.rsplit("-", 1)[-1]):json.loads(p.read_text())["deltas"] for p in root.glob("validation-*.json")}
            event = window_report(history, epoch, start=1)
            if event:
                event["note"] = "相对同一AFEM起点；固定裁块趋势，不是测试；只汇报，不自动降LR或停训。"
                atomic_json(root / f"window-{epoch:03d}.json", event)
                print(render(event), flush=True)
            atomic_json(root / f"interventions-{epoch:03d}.json", dict(records=self.interventions,
                note="Two fixed holdout crops/task only. Bypass retains CURRENT AFEM backbone; not independent control or semantic confidence."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-config", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    cfg = json.loads(args.study_config.read_text())
    check(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("Formal training requires CUDA; CPU tests never enter main")
    if cfg["precision"] == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use FP32 with a new tag")
    directory = ROOT / "experiment_checkpoints" / cfg["run_name"]
    resume, epoch = args.resume, 0
    if resume is None:
        paths = ([directory/"last.ckpt"] if (directory/"last.ckpt").exists() else [])+list(directory.glob("best-balanced-*.ckpt"))
        candidates = []
        for path in paths:
            _, saved_epoch = native_checkpoint(path, cfg)
            candidates.append((saved_epoch, path.name == "last.ckpt", path))
        if candidates:
            resume = max(candidates)[2]
    if resume:
        _, epoch = native_checkpoint(resume, cfg)
        if epoch >= cfg["epochs"]:
            print("Requested training already complete")
            return
    pl.seed_everything(cfg["seed"], workers=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    state = None if resume else clean_state_dict(load_payload(cfg["source_checkpoint"]))
    module = Experiment(cfg, source_state=state)
    del state
    print("Parameters: "+json.dumps(module.net.parameter_summary()), flush=True)
    if not resume:
        atomic_json(Path(cfg["report_directory"])/"initialization.json", dict(
            study_fingerprint=cfg["study_fingerprint"], source_checkpoint=cfg["source_checkpoint"],
            source_sha256=cfg["source_checkpoint_sha256"], source_afem_epoch=cfg["source_afem_epoch"],
            parameters=module.net.parameter_summary(), progress=0., no_fitting=True, fresh_AdamW_all_arms=True))
    training = FiveTaskDataset(data_args(cfg, "train", epoch))
    validation = FiveTaskDataset(data_args(cfg, "validation"))
    def loader(data, train):
        return DataLoader(data, batch_size=cfg["batch_size"] if train else 1,
            sampler=data.sampler if train else None, shuffle=False, drop_last=train, num_workers=cfg["num_workers"],
            persistent_workers=cfg["num_workers"] > 0, pin_memory=True,
            generator=torch.Generator().manual_seed(cfg["seed"]+(0 if train else 1)))
    best = FullImageBest(dirpath=directory, filename="best-balanced-{epoch:03d}-{val_score:.4f}",
        monitor="val_score", mode="max", save_top_k=1, save_on_train_epoch_end=False, auto_insert_metric_name=False)
    callbacks = ([BalancedCheckpointResume(best)] if resume else [])+[best, make_latest_checkpoint(directory)]
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=cfg["epochs"], precision=cfg["precision"],
        accumulate_grad_batches=cfg["accumulate_grad_batches"], callbacks=callbacks,
        logger=CSVLogger(ROOT/"experiment_logs", name=cfg["run_name"]), deterministic="warn",
        num_sanity_val_steps=0 if resume else -1, log_every_n_steps=50, enable_model_summary=False)
    trainer.fit(module, train_dataloaders=loader(training, True), val_dataloaders=loader(validation, False), ckpt_path=resume)
    atomic_json(directory/"training_complete.json", dict(epochs=cfg["epochs"], global_step=trainer.global_step,
        fingerprint=cfg["study_fingerprint"], best=best.best_model_path, last=str(directory/"last.ckpt")))


if __name__ == "__main__":
    main()
