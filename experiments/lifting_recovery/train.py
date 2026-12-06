"""Independent arm optimization after common, output-matched migration."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from experiments.cross_band_kernel.train import StudyExperiment as ReportingBase,StudyData,EpochSampler
from experiments.cross_band_kernel.run import verify_recipe
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import identity
from train_experiment import load_model_weights,make_latest_checkpoint,CompactCheckpointResume,batch_ssim
from utils.evaluation_progress import atomic_json,file_digest
from utils.dataset_utils import TASK_NAMES
from .model import AdaIR,optimizer_groups
from .run import ROOT,directories
from .prepare import prepare


class StudyExperiment(ReportingBase):
    def __init__(self,cfg,prepared):
        pl.LightningModule.__init__(self)
        self.cfg,self.prepared_sha256 = cfg,file_digest(prepared)
        self.save_hyperparameters(dict(cfg=cfg,model_variant="cart_ablation_lifting_recovery_"+cfg["arm"],
                                      prepared_sha256=self.prepared_sha256))
        torch.manual_seed(cfg["seed"])
        self.net = AdaIR(configuration="lifting_recovery_"+cfg["arm"])
        self.net.load_common(load_model_weights(prepared))
        source = Source()
        source.load_state_dict(load_model_weights(Path(cfg["init_ckpt"])),strict=True)
        object.__setattr__(self,"_reference",source.eval().requires_grad_(False))
        self.results,self.checkpoints = directories(cfg)
        self.history_path = self.results/"history.json"
        self.history = json.loads(self.history_path.read_text()) if self.history_path.exists() else []
        self._gradient_checked = False
        self.epoch_started = time.monotonic()
        groups = optimizer_groups(self.net,cfg["backbone_lr"],cfg["retained_lr"],cfg["new_lr"])
        self.trainability = {g["name"]:dict(parameters=sum(p.numel() for p in g["params"]),lr=g["lr"]) for g in groups}

    def configure_optimizers(self):
        return torch.optim.AdamW(optimizer_groups(self.net,self.cfg["backbone_lr"],self.cfg["retained_lr"],self.cfg["new_lr"]),
                                 betas=(.9,.999),eps=1e-8,weight_decay=.01)

    def on_save_checkpoint(self,checkpoint):
        checkpoint["lifting_recovery_recipe_sha256"] = identity(self.cfg)
        checkpoint["lifting_recovery_prepared_sha256"] = self.prepared_sha256

    def on_load_checkpoint(self,checkpoint):
        if (checkpoint.get("lifting_recovery_recipe_sha256")!=identity(self.cfg) or
            checkpoint.get("lifting_recovery_prepared_sha256")!=self.prepared_sha256):
            raise RuntimeError("Changed native lifting resume recipe/preparation")

    def on_train_epoch_start(self):
        self.epoch_started = time.monotonic()
        print(f"LIFTING_RECOVERY_{self.cfg['arm'].upper()} phase epoch {self.current_epoch+1}/{self.cfg['epochs']}; "
              f"LRs={[(g['name'],g['lr']) for g in self.trainer.optimizers[0].param_groups]}",flush=True)

    def on_after_backward(self):
        if self._gradient_checked:return
        record = {}
        for name,p in self.net.named_parameters():
            if not p.requires_grad:continue
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError("Missing/nonfinite gradient: "+name)
            if name.endswith((".core.predict.readout.weight",".core.update.readout.weight",".output.weight")) and name.startswith(("fre1.","fre2.","fre3.")):
                norm = float(p.grad.float().norm())
                if norm<=0:raise RuntimeError("Dead recovery/transform readout: "+name)
                record[name] = norm
        atomic_json(self.results/"first_backward.json",record)
        print("FIRST BACKWARD: "+json.dumps(record),flush=True)
        self._gradient_checked = True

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
                self.reference_cache.put(task,content,baseline);self.cache_misses+=1
            else:self.cache_hits+=1
            prediction,psnr,ssim = metrics(self.net(image.float()))
        if not all(math.isfinite(v) for v in (psnr,ssim)):
            raise RuntimeError("Nonfinite validation metric")
        row = self.statistics[task]
        for key,value in dict(count=1,psnr=psnr,ssim=ssim,base_psnr=baseline["psnr"],base_ssim=baseline["ssim"]).items():
            row[key]+=value
        for key,value in self.net.adapter_diagnostics().items():self.mechanism[key].append(float(value))
        if not self.trainer.sanity_checking and (self.current_epoch+1)%5==0 and task in (1,3) and row["count"]<=2:
            modes = ["no_detail_correction","no_coarse_correction"]
            if self.cfg["arm"] in ("lifting","conditioned"):modes.append("fixed_transform")
            if self.cfg["arm"]=="conditioned":modes.append("shuffle_condition")
            try:
                with torch.autocast(device_type=self.device.type,enabled=False):
                    for mode in modes:
                        self.net.set_intervention(mode)
                        altered,ap,_ = metrics(self.net(image.float()))
                        self.interventions.append(dict(task=TASK_NAMES[task],image=metadata[0][0],mode=mode,
                            delta_psnr=ap-psnr,output_change_rms=float((altered-prediction).square().mean().sqrt())))
            finally:self.net.set_intervention("native")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args();cfg=json.loads(args.config.read_text())
    verify_recipe(cfg)
    if not torch.cuda.is_available():raise RuntimeError("CUDA required for formal training")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pl.seed_everything(cfg["seed"],workers=True)
    results,checkpoints=directories(cfg)
    resume,start_epoch=None,0
    if args.resume:
        resume=checkpoints/"last.ckpt"
        saved=torch.load(resume,map_location="cpu",weights_only=False,mmap=True)
        start_epoch=int(saved["epoch"])+1
        if saved.get("lifting_recovery_recipe_sha256")!=identity(cfg):raise RuntimeError("Wrong resume recipe")
        expected=start_epoch*cfg["samples_per_epoch"]//(cfg["batch_size"]*cfg["accumulate"])
        if int(saved["global_step"])!=expected:raise RuntimeError("Only completed-epoch resume supported")
        del saved
    elif checkpoints.exists() and any(checkpoints.iterdir()):raise RuntimeError("Existing trained weights")
    prepared=prepare(cfg)
    module=StudyExperiment(cfg,prepared)
    best=ModelCheckpoint(dirpath=checkpoints,filename="best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}",
        monitor="val_macro_delta_psnr",mode="max",save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=False)
    callbacks=[EpochSampler(),best,make_latest_checkpoint(checkpoints)]
    if args.resume:callbacks.insert(0,CompactCheckpointResume(best))
    trainer=pl.Trainer(accelerator="gpu",devices=1,max_epochs=cfg["epochs"],precision=cfg["precision"],
        accumulate_grad_batches=cfg["accumulate"],logger=CSVLogger(str(ROOT/"experiment_logs"),
        name=cfg["tag"]+"-"+cfg["arm"],version=0),callbacks=callbacks,num_sanity_val_steps=0 if args.resume else -1,
        deterministic="warn",benchmark=False,check_val_every_n_epoch=1,log_every_n_steps=25,
        enable_model_summary=False,default_root_dir=results)
    trainer.fit(module,datamodule=StudyData(cfg,start_epoch),ckpt_path=str(resume) if resume else None,
                weights_only=False if resume else None)
    if not trainer.interrupted and trainer.current_epoch>=cfg["epochs"]:
        atomic_json(results/"complete.json",dict(status="complete",epochs=cfg["epochs"],
            best=best.best_model_path,last=str(checkpoints/"last.ckpt"),global_step=int(trainer.global_step)))


if __name__=="__main__":main()
