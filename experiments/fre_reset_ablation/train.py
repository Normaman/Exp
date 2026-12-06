"""Paired fresh-module study; whole active network trains on GT L1 only."""
import argparse
import json
import math
from pathlib import Path
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch

from experiments.afr_fre.train import StudyExperiment as ReportingBase
from experiments.cross_band_kernel.train import StudyData, EpochSampler
from experiments.cross_band_kernel.run import verify_recipe
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import identity
from train_experiment import load_model_weights, make_latest_checkpoint, CompactCheckpointResume, batch_ssim
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import AdaIR, optimizer_groups, initialization_record
from .run import ROOT, directories


class StudyExperiment(ReportingBase):
    def __init__(self, cfg):
        pl.LightningModule.__init__(self)
        self.cfg = cfg
        self.save_hyperparameters(dict(cfg=cfg, model_variant="cart_ablation_fre_reset_"+cfg["arm"]))
        state = load_model_weights(Path(cfg["init_ckpt"]))
        torch.manual_seed(cfg["seed"])
        self.net = AdaIR(configuration="fre_reset_"+cfg["arm"], source_state=state, reset_seed=cfg["seed"])
        reference = Source()
        reference.load_state_dict(state, strict=True)
        object.__setattr__(self,"_reference",reference.eval().requires_grad_(False))
        self.results,self.checkpoints = directories(cfg)
        self.history_path = self.results/"history.json"
        self.history = json.loads(self.history_path.read_text()) if self.history_path.exists() else []
        groups = optimizer_groups(self.net,cfg["backbone_lr"],cfg["retained_lr"],cfg["new_lr"])
        self.trainability = {g["name"]:dict(parameters=sum(p.numel() for p in g["params"]),lr=g["lr"]) for g in groups}
        self.initialization = initialization_record(self.net)
        self.epoch_started = time.monotonic()
        self._gradient_epoch = None

    def configure_optimizers(self):
        return torch.optim.AdamW(optimizer_groups(self.net,self.cfg["backbone_lr"],self.cfg["retained_lr"],self.cfg["new_lr"]),
                                 betas=(.9,.999),eps=1e-8,weight_decay=.01)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["fre_reset_recipe_sha256"] = identity(self.cfg)
        checkpoint["fre_reset_initialization"] = self.initialization

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("fre_reset_recipe_sha256") != identity(self.cfg) or checkpoint.get("fre_reset_initialization") != self.initialization:
            raise RuntimeError("Changed reset-study resume recipe/initialization")

    def on_fit_start(self):
        # This is the reproducible fresh construction, NOT the restored native
        # checkpoint on resume. Never compare trained tensors to initial ones.
        record = dict(self.initialization, groups=self.trainability,
            source_sha256=self.cfg["source_sha256"],
            paired_recipe_sha256=identity({k:v for k,v in self.cfg.items() if k != "arm"}),
            frozen=[n for n,p in self.net.named_parameters() if not p.requires_grad])
        for arm in ("A","B","C"):
            other = self.results.parent/arm/"initialization_load.json"
            if not other.exists():
                continue
            saved = json.loads(other.read_text())
            if (saved["paired_recipe_sha256"] != record["paired_recipe_sha256"] or
                    saved["source_sha256"] != record["source_sha256"] or saved["non_fre_sha256"] != record["non_fre_sha256"]):
                raise RuntimeError("Paired arms have different non-Fre initialization")
            if arm in ("B","C") and self.cfg["arm"] in ("B","C") and saved["reset_fre_sha256"] != record["reset_fre_sha256"]:
                raise RuntimeError("B/C fresh recovery tensors differ")
        atomic_json(self.results/"initialization_load.json",record)
        print("RESET INITIALIZATION: "+json.dumps(record),flush=True)

    def on_train_start(self):
        expected = self.trainer.datamodule.start_epoch
        actual = getattr(self.trainer.datamodule.sampler,"last_iterator_epoch",expected)
        if actual != expected or int(self.current_epoch) != expected:
            raise RuntimeError("Wrong prefetched/resumed epoch")

    def on_train_epoch_start(self):
        self.epoch_started = time.monotonic()
        print(f"FRE_RESET_{self.cfg['arm']} epoch {self.current_epoch+1}/{self.cfg['epochs']}; "
              f"LRs={[(g['name'],g['lr']) for g in self.trainer.optimizers[0].param_groups]}",flush=True)

    def on_after_backward(self):
        if self._gradient_epoch == self.current_epoch:
            return
        record = dict(epoch=self.current_epoch+1,global_step=int(self.global_step),parameters={})
        for name,p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError("Missing/nonfinite active gradient: "+name)
            if name.startswith(("fre1.","fre2.","fre3.")) and (name.endswith((".para1",".para2",".output.weight")) or
                    name.endswith(("predict.readout.weight","update.readout.weight"))):
                record["parameters"][name] = dict(gradient_norm=float(p.grad.float().norm()),value_norm=float(p.detach().float().norm()))
        record["note"] = "First microbatch each epoch; initial internal zero gradients are expected with original Fre para1=0. Not optimizer-update magnitudes."
        path = self.results/"gradient_history.json"
        history = json.loads(path.read_text()) if path.exists() else []
        atomic_json(path,[r for r in history if r["epoch"] < record["epoch"]]+[record])
        self._gradient_epoch = self.current_epoch

    def validation_step(self,batch,batch_idx):
        metadata,image,target = batch
        task,content = int(metadata[1][0]),metadata[2][0]
        baseline = self.reference_cache.get(task,content)
        def metrics(output):
            prediction = output.float().clamp(0,1)
            mse = (prediction-target.float()).square().mean().clamp_min(1e-12)
            return prediction,float(-10*mse.log10()),float(batch_ssim(prediction,target.float())[0])
        with torch.autocast(device_type=self.device.type,enabled=False):
            if baseline is None:
                self._reference.to(self.device)
                _,bp,bs = metrics(self._reference(image.float()))
                baseline = dict(psnr=bp,ssim=bs)
                self.reference_cache.put(task,content,baseline)
                self.cache_misses += 1
            else:
                self.cache_hits += 1
            prediction,psnr,ssim = metrics(self.net(image.float()))
        if not all(math.isfinite(v) for v in (psnr,ssim)):
            raise RuntimeError("Nonfinite validation metric")
        row = self.statistics[task]
        for key,value in dict(count=1,psnr=psnr,ssim=ssim,base_psnr=baseline["psnr"],base_ssim=baseline["ssim"]).items():
            row[key] += value
        for key,value in self.net.adapter_diagnostics().items():
            self.mechanism[key].append(float(value))
        if (self.cfg["arm"] != "A" and not self.trainer.sanity_checking and (self.current_epoch+1)%5 == 0
                and task in (1,3) and row["count"] <= self.cfg["audit_crops_per_task"]):
            modes = ["no_detail_correction","no_coarse_correction"]
            if self.cfg["arm"] == "C":
                modes.append("fixed_transform")
            try:
                with torch.autocast(device_type=self.device.type,enabled=False):
                    for mode in modes:
                        self.net.set_intervention(mode)
                        altered,ap,_ = metrics(self.net(image.float()))
                        self.interventions.append(dict(task=TASK_NAMES[task],image=metadata[0][0],mode=mode,
                            delta_psnr=ap-psnr,output_change_rms=float((altered-prediction).square().mean().sqrt())))
            finally:
                self.net.set_intervention("native")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    verify_recipe(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("Formal training requires CUDA; use --preflight-only for CPU checks")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pl.seed_everything(cfg["seed"],workers=True)
    results,weights = directories(cfg)
    resume,start_epoch = None,0
    if args.resume:
        resume = weights/"last.ckpt"
        saved = torch.load(resume,map_location="cpu",weights_only=False,mmap=True)
        start_epoch = int(saved["epoch"])+1
        expected = start_epoch*cfg["samples_per_epoch"]//(cfg["batch_size"]*cfg["accumulate"])
        if saved.get("fre_reset_recipe_sha256") != identity(cfg) or int(saved["global_step"]) != expected:
            raise RuntimeError("Only same-recipe completed-epoch resume supported")
        del saved
    elif weights.exists() and any(weights.iterdir()):
        raise RuntimeError("Existing weights; refusing overwrite")
    module = StudyExperiment(cfg)
    best = ModelCheckpoint(dirpath=weights,filename="best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}",
        monitor="val_macro_delta_psnr",mode="max",save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=False)
    callbacks = [EpochSampler(),best,make_latest_checkpoint(weights)]
    if args.resume:
        callbacks.insert(0,CompactCheckpointResume(best))
    trainer = pl.Trainer(accelerator="gpu",devices=1,max_epochs=cfg["epochs"],precision=cfg["precision"],
        accumulate_grad_batches=cfg["accumulate"],logger=CSVLogger(str(ROOT/"experiment_logs"),name=cfg["tag"]+"-"+cfg["arm"],version=0),
        callbacks=callbacks,num_sanity_val_steps=0 if args.resume else -1,deterministic="warn",benchmark=False,
        check_val_every_n_epoch=1,log_every_n_steps=25,enable_model_summary=False,default_root_dir=results)
    trainer.fit(module,datamodule=StudyData(cfg,start_epoch),ckpt_path=str(resume) if resume else None,
                weights_only=False if resume else None)
    if not trainer.interrupted and trainer.current_epoch >= cfg["epochs"]:
        atomic_json(results/"complete.json",dict(status="complete",epochs=cfg["epochs"],recipe_sha256=identity(cfg),
            best=best.best_model_path,last=str(weights/"last.ckpt"),global_step=int(trainer.global_step)))


if __name__ == "__main__":
    main()
