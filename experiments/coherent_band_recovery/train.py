"""Local V3 paired fine-tuning, invoked only by an explicit user command."""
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

from .model import AdaIR
from .run import ROOT, directories
from .training import PairedSampler, datasets, identity, load_arm, optimizer_groups
from experiments.local_band_transfer_v2.cached_validation import ReferenceMetricCache
from train_experiment import batch_ssim, make_latest_checkpoint
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest


class StudyData(pl.LightningDataModule):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg

    def setup(self,stage=None):
        if hasattr(self,"trainset"):return
        self.trainset,self.valset=datasets(self.cfg)
        self.sampler=PairedSampler(self.trainset.base.sample_ids,self.cfg["samples_per_epoch"],self.cfg["seed"])

    def loader(self,dataset,training):
        return DataLoader(dataset,batch_size=self.cfg["batch_size"] if training else 1,
            sampler=self.sampler if training else None,shuffle=False,drop_last=training,
            num_workers=self.cfg["num_workers"],persistent_workers=self.cfg["num_workers"]>0,
            pin_memory=True,generator=torch.Generator().manual_seed(self.cfg["seed"]+(0 if training else 1)))

    def train_dataloader(self):return self.loader(self.trainset,True)
    def val_dataloader(self):return self.loader(self.valset,False)


class EpochSampler(Callback):
    def on_train_epoch_start(self,trainer,pl_module):
        # Lightning also calls sampler.set_epoch before creating its iterator.
        trainer.datamodule.sampler.set_epoch(trainer.current_epoch)


class StudyExperiment(pl.LightningModule):
    def __init__(self,cfg):
        super().__init__()
        self.save_hyperparameters(dict(cfg=cfg,model_variant="coherent_band_"+cfg["arm"]))
        self.cfg=cfg
        self.net,reference,self.source_meta=load_arm(cfg)
        reference.eval().requires_grad_(False)
        # Fixed source is NOT registered/saved/optimized as part of the student.
        object.__setattr__(self,"_reference",reference)
        self._first_gradient_checked=False
        _,self.trainability=optimizer_groups(self.net,cfg["base_lr"],cfg["new_lr"])
        self.results,self.checkpoints=directories(cfg)
        self.history_path=self.results/"history.json"
        self.history=json.loads(self.history_path.read_text()) if self.history_path.exists() else []

    def forward(self,image):return self.net(image)

    def configure_optimizers(self):
        groups,_=optimizer_groups(self.net,self.cfg["base_lr"],self.cfg["new_lr"])
        # Same AdamW family/defaults as historical AdaIRExperiment, but a fresh
        # optimizer for ALL arms at this phase boundary. No LR scheduler.
        return torch.optim.AdamW(groups,betas=(.9,.999),eps=1e-8,weight_decay=.01)

    def on_save_checkpoint(self,checkpoint):
        checkpoint["coherent_recipe_sha256"]=identity(self.cfg)

    def on_load_checkpoint(self,checkpoint):
        if checkpoint.get("coherent_recipe_sha256")!=identity(self.cfg):
            raise RuntimeError("Wrong phase/arm/recipe checkpoint: refusing cross-arm or changed-policy resume")

    def on_fit_start(self):
        print("TRAINABILITY: "+json.dumps(self.trainability),flush=True)
        print(f"Source epoch {self.source_meta['epoch']}; NEW phase epoch {self.current_epoch+1}/{self.cfg['epochs']}. "
              "Encoder/latent/decoder/active frequency paths all unfrozen; no automatic LR changes.",flush=True)

    def on_train_epoch_start(self):
        self.epoch_started=time.monotonic()
        print(f"{self.cfg['arm'].upper()} phase epoch {self.current_epoch+1}/{self.cfg['epochs']}; "
              f"LRs={[(g['name'],g['lr']) for g in self.trainer.optimizers[0].param_groups]}",flush=True)

    def training_step(self,batch,batch_idx):
        _,image,target=batch
        prediction=self.net(image)
        loss=(prediction.float()-target.float()).abs().mean()
        if not torch.isfinite(loss):raise RuntimeError("Nonfinite L1: training interrupted, not silently continued")
        self.log("train_loss",loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=image.shape[0])
        return loss

    def on_after_backward(self):
        # One full audit per launch; it adds no repeated backward passes.
        if self._first_gradient_checked:return
        grads={n:p.grad for n,p in self.net.named_parameters() if p.requires_grad and p.grad is not None}
        if not all(torch.isfinite(g).all() for g in grads.values()):raise RuntimeError("Nonfinite first backward")
        prefix="backbone." if isinstance(self.net,AdaIR) else ""
        result={}
        for part in ("patch_embed.","encoder_level1.","encoder_level2.","encoder_level3.","latent.","decoder_level1."):
            magnitude=sum(float(g.detach().float().square().sum()) for n,g in grads.items() if n.startswith(prefix+part))**.5
            if not math.isfinite(magnitude) or magnitude<=0:raise RuntimeError(f"Missing active backbone gradient: {part}")
            result[part]=magnitude
        if isinstance(self.net,AdaIR):
            for level in (1,2,3):
                grad=getattr(self.net.backbone,f"fre{level}").spatial.score[-1].weight.grad
                norm=float(grad.float().norm()) if grad is not None else 0.
                if not math.isfinite(norm) or norm<=0:raise RuntimeError(f"Dead/nonfinite new score head at fre{level}")
                result[f"fre{level}.score_head"]=norm
        print("FIRST BACKWARD: "+json.dumps(result),flush=True)
        self._first_gradient_checked=True

    def on_validation_epoch_start(self):
        self.statistics=defaultdict(lambda:dict(count=0,psnr=0.,ssim=0.,base_psnr=0.,base_ssim=0.))
        self.cache_hits=self.cache_misses=0
        self.mechanism=defaultdict(list)
        self.interventions=[]
        if not hasattr(self,"reference_cache"):
            protocol=dict(source_sha256=self.cfg["source_sha256"],seed=self.cfg["seed"],patch=self.cfg["patch_size"],
                train_root=self.cfg["train_root"],lists_sha256=self.cfg["lists_sha256"],
                code_sha256=self.cfg["code_sha256"],precision="FP32_no_TF32",torch=str(torch.__version__),
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(self.device))
            cache_dir=self.results.parent/"reference_cache"
            self.reference_cache=ReferenceMetricCache(cache_dir,protocol)

    def validation_step(self,batch,batch_idx):
        metadata,image,target=batch
        task=int(metadata[1][0]); content=metadata[2][0]
        baseline=self.reference_cache.get(task,content)
        # Explicit FP32 for BOTH the frozen source and current validation model.
        # Training retains BF16. Cache never skips current-model validation.
        with torch.autocast(device_type=self.device.type,enabled=False):
            if baseline is None:
                self._reference.to(self.device)
                baseline_prediction=self._reference(image.float()).clamp(0,1)
                mse=(baseline_prediction-target.float()).square().mean().clamp_min(1e-12)
                baseline=dict(psnr=float(-10*mse.log10()),ssim=float(batch_ssim(baseline_prediction,target.float())[0]))
                self.reference_cache.put(task,content,baseline);self.cache_misses+=1
            else:self.cache_hits+=1
            prediction=self.net(image.float()).clamp(0,1)
            mse=(prediction-target.float()).square().mean().clamp_min(1e-12)
            psnr=float(-10*mse.log10());ssim=float(batch_ssim(prediction,target.float())[0])
        if not all(math.isfinite(v) for v in (psnr,ssim)):raise RuntimeError("Nonfinite validation")
        row=self.statistics[task]
        row["count"]+=1;row["psnr"]+=psnr;row["ssim"]+=ssim
        row["base_psnr"]+=baseline["psnr"];row["base_ssim"]+=baseline["ssim"]
        if isinstance(self.net,AdaIR):
            for level in (1,2,3):
                for key,value in getattr(self.net.backbone,f"fre{level}").spatial.latest_stats.items():
                    self.mechanism[f"fre{level}.{key}"].append(float(value))
            # Small, FIXED validation subset; never changes checkpoint selection.
            # Four modes x two crops x rain/noise, every fifth epoch only.
            if (self.current_epoch+1)%5==0 and task in (1,3) and row["count"]<=2:
                try:
                    with torch.autocast(device_type=self.device.type,enabled=False):
                        for mode in ("fixed_weights","no_condition","shuffle_condition","shuffle_weights"):
                            self.net.set_intervention(mode)
                            altered=self.net(image.float()).clamp(0,1)
                            changed_mse=(altered-target.float()).square().mean().clamp_min(1e-12)
                            self.interventions.append(dict(task=TASK_NAMES[task],image=metadata[0][0],mode=mode,
                                delta_psnr=float(-10*changed_mse.log10())-psnr,
                                clipped_output_change_rms=float((altered-prediction).square().mean().sqrt())))
                finally:
                    self.net.set_intervention("native")

    def on_validation_epoch_end(self):
        if set(self.statistics)!={1,3,4,5,6}:raise RuntimeError("Validation must contain all five tasks")
        tasks={}
        for task,record in self.statistics.items():
            count=record["count"]
            row={key:value/count for key,value in record.items() if key!="count"}
            row.update(count=count,delta_psnr=row["psnr"]-row["base_psnr"],delta_ssim=row["ssim"]-row["base_ssim"])
            tasks[TASK_NAMES[task]]=row
            for key in ("psnr","ssim","delta_psnr","delta_ssim"):
                self.log(f"val_{key}_{TASK_NAMES[task]}",row[key],on_epoch=True)
        macro=sum(row["delta_psnr"] for row in tasks.values())/5
        self.log("val_macro_delta_psnr",macro,on_epoch=True,prog_bar=True)
        phase_epoch=self.current_epoch+1
        entry=dict(phase_epoch=phase_epoch,source_epoch=self.source_meta["epoch"],global_step=int(self.global_step),
            tasks=tasks,macro_delta_psnr=macro,lr={g["name"]:g["lr"] for g in self.trainer.optimizers[0].param_groups},
            mechanism={k:sum(v)/len(v) for k,v in self.mechanism.items()},
            interventions=self.interventions,
            elapsed_epoch_seconds=time.monotonic()-self.epoch_started,
            reference_cache=dict(hits=self.cache_hits,misses=self.cache_misses))
        # Last.ckpt is authoritative on resume: replace an orphan validation
        # record if interruption occurred between logging and checkpoint save.
        self.history=[r for r in self.history if r["phase_epoch"]<phase_epoch]+[entry]
        atomic_json(self.history_path,self.history)
        self.reference_cache.flush();self._reference.cpu()
        print("VALIDATION "+json.dumps(entry),flush=True)
        if phase_epoch%5==0:
            current=self.history[-5:]; previous=self.history[-10:-5]
            report={task:dict(recent_mean_psnr=sum(r["tasks"][task]["psnr"] for r in current)/len(current)) for task in tasks}
            if len(previous)==5:
                for task in tasks:
                    earlier=sum(r["tasks"][task]["psnr"] for r in previous)/5
                    report[task].update(previous_mean_psnr=earlier,change=report[task]["recent_mean_psnr"]-earlier)
            print("FIVE-EPOCH REPORT (informational only; no LR change or early stopping): "+json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args();cfg=json.loads(args.config.read_text())
    for name,digest in cfg["code_sha256"].items():
        if file_digest(ROOT/name)!=digest:raise RuntimeError(f"Implementation changed: {name}")
    if file_digest(cfg["init_ckpt"])!=cfg["source_sha256"]:raise RuntimeError("Source checkpoint changed")
    for name,digest in cfg["lists_sha256"].items():
        if file_digest(Path(cfg["lists_root"])/name)!=digest:raise RuntimeError("Dataset lists changed")
    if not torch.cuda.is_available():raise RuntimeError("Local training script requires CUDA; use CPU preflight separately")
    if torch.cuda.mem_get_info()[0]<4500*2**20:raise RuntimeError("Less than4.5GiB CUDA memory free; no process was stopped")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    pl.seed_everything(cfg["seed"],workers=True)
    module=StudyExperiment(cfg)
    results,checkpoints=directories(cfg)
    if not args.resume and (checkpoints.exists() and any(checkpoints.iterdir())):
        raise RuntimeError("Refusing to overwrite checkpoints; use queue --resume")
    best=ModelCheckpoint(dirpath=checkpoints,filename="best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}",
        monitor="val_macro_delta_psnr",mode="max",save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=True)
    last=make_latest_checkpoint(checkpoints)
    logger=CSVLogger(str(ROOT/"experiment_logs"),name=cfg["tag"]+"-"+cfg["arm"],version=0)
    trainer=pl.Trainer(accelerator="gpu",devices=1,max_epochs=cfg["epochs"],precision=cfg["precision"],
        accumulate_grad_batches=cfg["accumulate"],logger=logger,callbacks=[EpochSampler(),best,last],
        num_sanity_val_steps=0,check_val_every_n_epoch=1,log_every_n_steps=25,deterministic="warn",
        enable_model_summary=False,default_root_dir=results)
    resume=checkpoints/"last.ckpt" if args.resume else None
    if resume is not None and not resume.is_file():raise FileNotFoundError(resume)
    trainer.fit(module,datamodule=StudyData(cfg),ckpt_path=str(resume) if resume is not None else None)
    atomic_json(results/"complete.json",dict(status="complete",phase_epochs=cfg["epochs"],source_epoch=module.source_meta["epoch"],
        best=best.best_model_path,last=str(checkpoints/"last.ckpt"),global_step=int(trainer.global_step)))


if __name__=="__main__":main()
