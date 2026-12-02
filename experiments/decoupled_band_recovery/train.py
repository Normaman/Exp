"""Explicit V4 training entry, sharing dataset/metric policy without V3 edits."""
import argparse
import json
import math
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch

from experiments.coherent_band_recovery.train import StudyExperiment as PreviousExperiment,StudyData,EpochSampler
from experiments.coherent_band_recovery.training import identity,optimizer_groups
from train_experiment import batch_ssim,make_latest_checkpoint
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,file_digest
from .loading import load_arm
from .run import ROOT,directories


class StudyExperiment(PreviousExperiment):
    def __init__(self,cfg):
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(dict(cfg=cfg,model_variant="decoupled_band_"+cfg["arm"]))
        self.cfg=cfg;self.net,reference,self.source_meta=load_arm(cfg)
        reference.eval().requires_grad_(False);object.__setattr__(self,"_reference",reference)
        self._first_gradient_checked=False
        _,self.trainability=optimizer_groups(self.net,cfg["base_lr"],cfg["new_lr"])
        self.results,self.checkpoints=directories(cfg);self.history_path=self.results/"history.json"
        self.history=json.loads(self.history_path.read_text()) if self.history_path.exists() else []

    def on_save_checkpoint(self,checkpoint):checkpoint["decoupled_recipe_sha256"]=identity(self.cfg)

    def on_load_checkpoint(self,checkpoint):
        if checkpoint.get("decoupled_recipe_sha256")!=identity(self.cfg):raise RuntimeError("Wrong V4 phase/arm/recipe")

    def on_after_backward(self):
        if self._first_gradient_checked:return
        grads={n:p.grad for n,p in self.net.named_parameters() if p.requires_grad and p.grad is not None}
        if not all(torch.isfinite(g).all() for g in grads.values()):raise RuntimeError("Nonfinite first backward")
        result={}
        for part in ("patch_embed.","encoder_level1.","encoder_level2.","encoder_level3.","latent.","decoder_level1."):
            norm=sum(float(g.float().square().sum()) for n,g in grads.items() if n.startswith("backbone."+part))**.5
            if not math.isfinite(norm) or norm<=0:raise RuntimeError(f"Missing backbone gradient: {part}")
            result[part]=norm
        if self.cfg["arm"]!="base":
            for level in (1,2,3):
                op=getattr(self.net.backbone,f"fre{level}").spatial
                score=op.score[-1].weight.grad
                sn=float(score.float().norm()) if score is not None else 0.
                if not math.isfinite(sn) or sn<=0:raise RuntimeError("Dead reference head")
                result[f"fre{level}.score"]=sn
                vn=sum(float(v[-1].weight.grad.float().square().sum()) for v in op.values if v[-1].weight.grad is not None)**.5
                if not math.isfinite(vn) or (self.cfg["arm"].startswith("decoupled_") and vn<=0):raise RuntimeError("Dead decoupled value readouts")
                result[f"fre{level}.value_readouts"]=vn
        print("FIRST BACKWARD (decoupled values must learn immediately): "+json.dumps(result),flush=True)
        self._first_gradient_checked=True

    def validation_step(self,batch,batch_idx):
        metadata,image,target=batch;task=int(metadata[1][0]);content=metadata[2][0]
        baseline=self.reference_cache.get(task,content)
        with torch.autocast(device_type=self.device.type,enabled=False):
            if baseline is None:
                self._reference.to(self.device)
                base=self._reference(image.float()).clamp(0,1)
                mse=(base-target.float()).square().mean().clamp_min(1e-12)
                baseline=dict(psnr=float(-10*mse.log10()),ssim=float(batch_ssim(base,target.float())[0]))
                self.reference_cache.put(task,content,baseline);self.cache_misses+=1
            else:self.cache_hits+=1
            prediction=self.net(image.float()).clamp(0,1)
            mse=(prediction-target.float()).square().mean().clamp_min(1e-12)
            psnr=float(-10*mse.log10());ssim=float(batch_ssim(prediction,target.float())[0])
        if not all(math.isfinite(v) for v in (psnr,ssim)):raise RuntimeError("Nonfinite validation")
        row=self.statistics[task];row["count"]+=1;row["psnr"]+=psnr;row["ssim"]+=ssim
        row["base_psnr"]+=baseline["psnr"];row["base_ssim"]+=baseline["ssim"]
        for level in (1,2,3):
            for key,value in getattr(self.net.backbone,f"fre{level}").spatial.latest_stats.items():
                self.mechanism[f"fre{level}.{key}"].append(float(value))
        if self.cfg["arm"]!="base" and (self.current_epoch+1)%5==0 and task in (1,3) and row["count"]<=2:
            try:
                with torch.autocast(device_type=self.device.type,enabled=False):
                    for mode in ("off","fixed_references","image_shared","identity_values","no_router_condition",
                                 "shuffle_router_condition","no_value_condition","shuffle_scores"):
                        self.net.set_intervention(mode);altered=self.net(image.float()).clamp(0,1)
                        mse=(altered-target.float()).square().mean().clamp_min(1e-12)
                        self.interventions.append(dict(task=TASK_NAMES[task],image=metadata[0][0],mode=mode,
                            delta_psnr=float(-10*mse.log10())-psnr,
                            clipped_output_change_rms=float((altered-prediction).square().mean().sqrt())))
            finally:self.net.set_intervention("native")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",type=Path,required=True);p.add_argument("--resume",action="store_true")
    args=p.parse_args();cfg=json.loads(args.config.read_text())
    for name,digest in cfg["code_sha256"].items():
        if file_digest(ROOT/name)!=digest:raise RuntimeError(f"Implementation changed: {name}")
    if file_digest(cfg["init_ckpt"])!=cfg["source_sha256"]:raise RuntimeError("Pinned V3 source changed")
    for name,digest in cfg["lists_sha256"].items():
        if file_digest(Path(cfg["lists_root"])/name)!=digest:raise RuntimeError("Data lists changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<4500*2**20:raise RuntimeError("Requires CUDA and >=4.5GiB free")
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;pl.seed_everything(cfg["seed"],workers=True)
    module=StudyExperiment(cfg);results,checkpoints=directories(cfg)
    if not args.resume and checkpoints.exists() and any(checkpoints.iterdir()):raise RuntimeError("Use --resume; never overwrite weights")
    best=ModelCheckpoint(dirpath=checkpoints,filename="best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}",
        monitor="val_macro_delta_psnr",mode="max",save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=True)
    logger=CSVLogger(str(ROOT/"experiment_logs"),name=cfg["tag"]+"-"+cfg["arm"],version=0)
    trainer=pl.Trainer(accelerator="gpu",devices=1,max_epochs=cfg["epochs"],precision=cfg["precision"],
        accumulate_grad_batches=cfg["accumulate"],logger=logger,callbacks=[EpochSampler(),best,make_latest_checkpoint(checkpoints)],
        num_sanity_val_steps=0,check_val_every_n_epoch=1,log_every_n_steps=25,deterministic="warn",enable_model_summary=False,
        default_root_dir=results)
    resume=checkpoints/"last.ckpt" if args.resume else None
    if resume is not None and not resume.is_file():raise FileNotFoundError(resume)
    trainer.fit(module,datamodule=StudyData(cfg),ckpt_path=str(resume) if resume is not None else None)
    atomic_json(results/"complete.json",dict(status="complete",phase_epochs=cfg["epochs"],source_v3_phase_epoch=module.source_meta["epoch"],
        best=best.best_model_path,last=str(checkpoints/"last.ckpt"),global_step=int(trainer.global_step)))


if __name__=="__main__":main()
