"""Three-scale FMRNet-inspired Fre replacement; independent B/D supervision, no fit, constant LR."""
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
from experiments.cross_band_kernel.train import StudyData,EpochSampler
from experiments.cross_band_kernel.run import verify_recipe
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import identity
from train_experiment import load_model_weights,make_latest_checkpoint,CompactCheckpointResume,batch_ssim
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import AdaIR,optimizer_groups,initialization_record
from .run import ROOT,directories
from .audit import raw_statistics,assert_safe_raw_statistics
from .operators import AUDITS
from .losses import reconstruction_terms,GradientBudget
from .structure_metrics import fixed_regions,region_metrics


class StudyExperiment(ReportingBase):
    def __init__(self,cfg):
        pl.LightningModule.__init__(self)
        self.cfg = cfg
        self.save_hyperparameters(dict(cfg=cfg,model_variant="cart_ablation_fmr_fre_v2_"+cfg["arm"]))
        state = load_model_weights(Path(cfg["init_ckpt"]))
        torch.manual_seed(cfg["seed"])
        self.net = AdaIR(configuration="fmr_fre_v2_"+cfg["arm"],source_state=state)
        for level in (1,2,3):
            if getattr(self.net,f"fre{level}").para1.detach().abs().sum() == 0:
                raise RuntimeError("Trained nonzero original para1 required; do not combine a zero scale and zero output head")
        source = Source()
        source.load_state_dict(state,strict=True)
        object.__setattr__(self,"_reference",source.eval().requires_grad_(False))
        self.results,self.checkpoints = directories(cfg)
        self.history_path = self.results/"history.json"
        self.history = json.loads(self.history_path.read_text()) if self.history_path.exists() else []
        groups = optimizer_groups(self.net,cfg["backbone_lr"],cfg["retained_lr"],cfg["new_lr"])
        self.trainability = {g["name"]:dict(parameters=sum(p.numel() for p in g["params"]),lr=g["lr"]) for g in groups}
        self.initialization = initialization_record(self.net)
        self.epoch_started = time.monotonic()
        self._gradient_epoch = None
        self._validation_handles = []
        self.aux_budget = GradientBudget(cfg["aux_gradient_ratio"],cfg["gradient_probe_interval"])
        self._aux_probe_records = []

    def training_step(self,batch,batch_idx):
        _,image,target = batch
        prediction,auxiliary = self.net(image,return_aux=True)
        terms = reconstruction_terms(prediction,target,auxiliary,self.cfg["aux_weights"])
        probe = self.aux_budget.calibrate(terms["main"],terms["auxiliary"],
            self.net.gradient_probe_parameters(),int(self.global_step))
        if probe is not None:
            self._aux_probe_records.append(dict(epoch=self.current_epoch+1,**probe))
        loss = terms["main"]+self.aux_budget.scale*terms["auxiliary"]
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite combined recovery loss")
        self.log("train_loss",loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=image.shape[0])
        for key,value in terms.items():
            self.log("train_"+key,value,on_step=False,on_epoch=True,batch_size=image.shape[0])
        self.log("aux_gradient_scale",self.aux_budget.scale,on_step=False,on_epoch=True,batch_size=image.shape[0])
        return loss

    def on_train_epoch_end(self):
        path = self.results/"aux_gradient_history.json"
        history = json.loads(path.read_text()) if path.exists() else []
        epoch = self.current_epoch+1
        records = [r for r in self._aux_probe_records if r["epoch"] == epoch]
        atomic_json(path,[r for r in history if r["epoch"] < epoch]+records)
        self._aux_probe_records = []
        if records:
            print("AUX GRADIENT PROBES: "+json.dumps(dict(epoch=epoch,probes=len(records),
                mean_scale=sum(r["scale"] for r in records)/len(records),
                max_sampled_scaled_ratio=max(r["scaled_probe_ratio"] for r in records))),flush=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(optimizer_groups(self.net,self.cfg["backbone_lr"],self.cfg["retained_lr"],self.cfg["new_lr"]),
            betas=(.9,.999),eps=1e-8,weight_decay=.01)

    def on_save_checkpoint(self,checkpoint):
        checkpoint["fmr_v2_recipe_sha256"] = identity(self.cfg)
        checkpoint["fmr_v2_initialization"] = self.initialization
        checkpoint["fmr_v2_aux_budget"] = self.aux_budget.state()

    def on_load_checkpoint(self,checkpoint):
        if (checkpoint.get("fmr_v2_recipe_sha256") != identity(self.cfg) or
                checkpoint.get("fmr_v2_initialization") != self.initialization):
            raise RuntimeError("Wrong native FMR V2 checkpoint or changed recipe")
        self.aux_budget.load(checkpoint["fmr_v2_aux_budget"])

    def on_fit_start(self):
        atomic_json(self.results/"initialization_load.json",dict(self.initialization,groups=self.trainability,
            source_sha256=self.cfg["source_sha256"],discarded_source_fre_keys=self.net.discarded_keys))
        print("FMR FRE: "+json.dumps(self.initialization),flush=True)

    def on_train_epoch_start(self):
        self.epoch_started = time.monotonic()
        print(f"FMR_FRE_{self.cfg['arm']} epoch {self.current_epoch+1}/{self.cfg['epochs']}; "
            f"LRs={[(g['name'],g['lr']) for g in self.trainer.optimizers[0].param_groups]}",flush=True)

    def on_train_start(self):
        expected = self.trainer.datamodule.start_epoch
        actual = getattr(self.trainer.datamodule.sampler,"last_iterator_epoch",expected)
        if actual != expected or int(self.current_epoch) != expected:
            raise RuntimeError("Wrong prefetched/resumed epoch")
        path = self.results/"initial_scale_audit.json"
        if not path.is_file():
            raise RuntimeError("Missing full pre-update initialization audit")
        audit = json.loads(path.read_text())
        if audit.get("recipe_sha256") != identity(self.cfg) or audit.get("status") != "passed":
            raise RuntimeError("Invalid amplitude audit; optimization cannot start")

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._capture_native,self._native_stats = False,{}
        def stage_hook(level):
            def capture(module,inputs,output):
                if self._capture_native:
                    self._native_stats[f"fre{level}_input_rms"] = float(inputs[1].detach().float().square().mean().sqrt())
                    value = output[0] if isinstance(output,tuple) else output
                    self._native_stats[f"fre{level}_output_rms"] = float(value.detach().float().square().mean().sqrt())
            return capture
        def output_hook(module,inputs,output):
            if self._capture_native:
                self._native_stats.update(raw_statistics(output[0] if isinstance(output,tuple) else output))
                self._capture_native = False
        self._validation_handles = [getattr(self.net,f"fre{i}").register_forward_hook(stage_hook(i)) for i in (1,2,3)]
        self._validation_handles.append(self.net.register_forward_hook(output_hook))

    def on_validation_epoch_end(self):
        initial = self.trainer.sanity_checking
        values = {key:sum(self.mechanism[key])/len(self.mechanism[key]) for key in ("raw_rms","outside_01_fraction")}
        try:
            super().on_validation_epoch_end()
        finally:
            for handle in self._validation_handles:
                handle.remove()
            self._validation_handles = []
        if initial:
            report = dict(recipe_sha256=identity(self.cfg),images=sum(r["count"] for r in self.statistics.values()),
                optimizer_updates=0,raw=values,status="passed",note="Numerical amplitude guard, not a PSNR gate or proof of mechanism benefit")
            try:
                assert_safe_raw_statistics(values)
            except RuntimeError:
                report["status"] = "failed"
                atomic_json(self.results/"initial_scale_audit.json",report)
                raise
            atomic_json(self.results/"initial_scale_audit.json",report)

    def on_after_backward(self):
        if self._gradient_epoch == self.current_epoch:
            return
        record = dict(epoch=self.current_epoch+1,global_step=int(self.global_step),parameters={})
        for name,p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError("Missing/nonfinite gradient: "+name)
            if name.startswith(("fre1.","fre2.","fre3.")):
                record["parameters"][name] = dict(gradient_norm=float(p.grad.float().norm()),value_norm=float(p.detach().float().norm()))
        record["note"] = "Separate zero B/D feature readouts and nonzero RGB readouts; auxiliary supervision opens D even without direct D-to-background concatenation."
        path = self.results/"gradient_history.json"
        history = json.loads(path.read_text()) if path.exists() else []
        atomic_json(path,[r for r in history if r["epoch"] < record["epoch"]]+[record])
        self._gradient_epoch = self.current_epoch

    def validation_step(self,batch,batch_idx):
        self._capture_native,self._native_stats = True,{}
        metadata,image,target = batch
        task,content = int(metadata[1][0]),metadata[2][0]
        baseline = self.reference_cache.get(task,content)
        def metrics(value):
            pred = value.float().clamp(0,1)
            mse = (pred-target.float()).square().mean().clamp_min(1e-12)
            return pred,float(-10*mse.log10()),float(batch_ssim(pred,target.float())[0])
        try:
            with torch.autocast(device_type=self.device.type,enabled=False):
                if baseline is None:
                    self._reference.to(self.device)
                    _,bp,bs = metrics(self._reference(image.float()))
                    baseline = dict(psnr=bp,ssim=bs)
                    self.reference_cache.put(task,content,baseline)
                    self.cache_misses += 1
                else:
                    self.cache_hits += 1
                raw_prediction,stage_outputs = self.net(image.float(),return_aux=True)
                prediction,psnr,ssim = metrics(raw_prediction)
                auxiliary_terms = reconstruction_terms(raw_prediction,target,stage_outputs,self.cfg["aux_weights"])
            if not all(math.isfinite(v) for v in (psnr,ssim)):
                raise RuntimeError("Nonfinite validation metric")
            row = self.statistics[task]
            for key,value in dict(count=1,psnr=psnr,ssim=ssim,base_psnr=baseline["psnr"],base_ssim=baseline["ssim"]).items():
                row[key] += value
            for key,value in {**self.net.adapter_diagnostics(),**self._native_stats}.items():
                self.mechanism[key].append(float(value))
            for key,value in auxiliary_terms.items():
                self.mechanism[f"{TASK_NAMES[task]}_reconstruction_{key}"].append(float(value))
            native_regions = None
            if task in (1,3):
                regions,clean_grad = fixed_regions(image,target)
                native_regions = region_metrics(prediction,target,regions,clean_grad)
                for key,value in native_regions.items():
                    self.mechanism[f"{TASK_NAMES[task]}_{key}"].append(value)
                for key,value in region_metrics(image,target,regions,clean_grad).items():
                    self.mechanism[f"{TASK_NAMES[task]}_input_{key}"].append(value)
            if not self.trainer.sanity_checking and (self.current_epoch+1)%5 == 0 and task in (1,3) and row["count"] <= self.cfg["audit_crops_per_task"]:
                try:
                    with torch.autocast(device_type=self.device.type,enabled=False):
                        for mode in AUDITS[1:]:
                            self.net.set_intervention(mode)
                            altered,ap,_ = metrics(self.net(image.float()))
                            changes = region_metrics(altered,target,regions,clean_grad)
                            self.interventions.append(dict(task=TASK_NAMES[task],image=metadata[0][0],mode=mode,
                                delta_psnr=ap-psnr,output_change_rms=float((altered-prediction).square().mean().sqrt()),
                                region_metrics=changes,region_delta={k:v-native_regions[k] for k,v in changes.items()}))
                finally:
                    self.net.set_intervention("native")
        finally:
            self._capture_native = False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    verify_recipe(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("Formal training requires CUDA; --audit-only supports CPU")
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
        if saved.get("fmr_v2_recipe_sha256") != identity(cfg) or int(saved["global_step"]) != expected:
            raise RuntimeError("Only same-recipe complete-epoch native resume supported")
        del saved
    elif weights.exists() and any(weights.iterdir()):
        raise RuntimeError("Existing trained weights; refusing overwrite")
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

