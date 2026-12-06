"""Same A/B/C budget, preserved skip interfaces, full pre-update audit."""
import argparse
import json
from pathlib import Path
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch

from experiments.fre_reset_ablation.train import StudyExperiment as ReportingBase
from experiments.cross_band_kernel.train import StudyData,EpochSampler
from experiments.cross_band_kernel.run import verify_recipe
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import identity
from train_experiment import load_model_weights,make_latest_checkpoint,CompactCheckpointResume
from utils.evaluation_progress import atomic_json
from .model import AdaIR,initialization_record,optimizer_groups
from .audit import raw_statistics,assert_safe_raw_statistics
from .run import ROOT,directories


class StudyExperiment(ReportingBase):
    def __init__(self,cfg):
        pl.LightningModule.__init__(self)
        self.cfg = cfg
        self.save_hyperparameters(dict(cfg=cfg,model_variant="cart_ablation_fre_scale_reset_"+cfg["arm"]))
        state = load_model_weights(Path(cfg["init_ckpt"]))
        torch.manual_seed(cfg["seed"])
        self.net = AdaIR(configuration="fre_scale_reset_"+cfg["arm"],source_state=state,reset_seed=cfg["seed"])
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

    def configure_optimizers(self):
        return torch.optim.AdamW(optimizer_groups(self.net,self.cfg["backbone_lr"],self.cfg["retained_lr"],self.cfg["new_lr"]),
            betas=(.9,.999),eps=1e-8,weight_decay=.01)

    def on_save_checkpoint(self,checkpoint):
        checkpoint["fre_scale_reset_recipe_sha256"] = identity(self.cfg)
        checkpoint["fre_scale_reset_initialization"] = self.initialization

    def on_load_checkpoint(self,checkpoint):
        if (checkpoint.get("fre_scale_reset_recipe_sha256") != identity(self.cfg) or
                checkpoint.get("fre_scale_reset_initialization") != self.initialization):
            raise RuntimeError("Wrong scale-safe checkpoint/recipe; v1 reset cannot be resumed here")

    def on_fit_start(self):
        for arm in ("A","B","C"):
            path = self.results.parent/arm/"initialization_load.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if saved.get("preserved_skip_sha256") != self.initialization["preserved_skip_sha256"]:
                    raise RuntimeError("Paired arms have different pretrained skip scales")
        super().on_fit_start()

    def on_train_start(self):
        super().on_train_start()
        path = self.results/"initial_scale_audit.json"
        if not path.is_file():
            raise RuntimeError("Missing full pre-update initialization audit")
        record = json.loads(path.read_text())
        if record.get("recipe_sha256") != identity(self.cfg) or record.get("status") != "passed":
            raise RuntimeError("Invalid initial scale audit; no optimization allowed")

    def on_train_epoch_start(self):
        self.epoch_started = time.monotonic()
        print(f"FRE_SCALE_RESET_{self.cfg['arm']} epoch {self.current_epoch+1}/{self.cfg['epochs']}; "
              f"LRs={[(g['name'],g['lr']) for g in self.trainer.optimizers[0].param_groups]}",flush=True)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._capture_native = False
        self._native_stats = {}
        def stage_hook(level):
            def capture(module,inputs,output):
                if self._capture_native:
                    self._native_stats[f"fre{level}_input_rms"] = float(inputs[1].detach().float().square().mean().sqrt())
                    self._native_stats[f"fre{level}_output_rms"] = float(output.detach().float().square().mean().sqrt())
            return capture
        def output_hook(module,inputs,output):
            if self._capture_native:
                self._native_stats.update(raw_statistics(output))
                self._capture_native = False
        self._validation_handles = [getattr(self.net,f"fre{i}").register_forward_hook(stage_hook(i)) for i in (1,2,3)]
        self._validation_handles.append(self.net.register_forward_hook(output_hook))

    def validation_step(self,batch,batch_idx):
        self._native_stats = {}
        self._capture_native = True
        try:
            super().validation_step(batch,batch_idx)
            # Subsequent intervention forwards do not overwrite native stats.
            for key,value in self._native_stats.items():
                self.mechanism[key].append(value)
        finally:
            self._capture_native = False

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
                optimizer_updates=0,raw=values,status="passed",note="Amplitude safety only, NOT proof of mechanism effectiveness or source equivalence")
            try:
                assert_safe_raw_statistics(values)
            except RuntimeError:
                report["status"] = "failed"
                atomic_json(self.results/"initial_scale_audit.json",report)
                raise
            atomic_json(self.results/"initial_scale_audit.json",report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    verify_recipe(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for formal training; --audit-only supports CPU")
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
        if saved.get("fre_scale_reset_recipe_sha256") != identity(cfg) or int(saved["global_step"]) != expected:
            raise RuntimeError("Only same-recipe, completed-epoch native resume is supported")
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
