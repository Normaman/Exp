"""Non-persistent-weight audit: native/cold/warm full validation + batch8 sandbox.

Sandbox optimizer updates are discarded. Never writes a model checkpoint,
training_complete.json, or any formal training CSV. Only cache/audit JSON.
"""
import argparse
import copy
import inspect
import json
from pathlib import Path
import time
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader, Subset
import train_experiment as shared
from .batch8_run import cached_command
from .cached_train import install
from .continue_run import file_hash, torch_load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    before = file_hash(cfg["source_checkpoint"])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    pl.seed_everything(cfg["source_recipe"]["seed"], workers=True)
    original_module, original_data = install(cfg["reference_cache"])
    saved = torch_load(cfg["prepared_checkpoint"])
    options = shared.build_parser().parse_args(cached_command(cfg, args.config)[6:])
    val_options = copy.deepcopy(options); val_options.dataset_split = "validation"
    val_data = shared.AdaIRTrainDataset(val_options)
    val_loader = DataLoader(val_data, batch_size=1, num_workers=2, persistent_workers=True)
    parameters = inspect.signature(original_module.__init__).parameters
    kwargs = {k: v for k, v in saved["hyper_parameters"].items() if k in parameters}
    kwargs["init_backbone"] = None

    def construct():
        module = shared.AdaIRExperiment(**kwargs)
        module.load_state_dict(saved["state_dict"], strict=True)
        return module

    module = construct().eval().cuda()
    module.log = lambda *a, **kw: None
    module.log_dict = lambda *a, **kw: None
    runs = []
    for mode in ("native", "cache_cold", "cache_warm"):
        original_module.on_validation_epoch_start(module) if mode == "native" else module.on_validation_epoch_start()
        torch.cuda.synchronize(); started = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i, (metadata, x, y) in enumerate(val_loader):
                metadata[1] = metadata[1].cuda()
                batch = metadata, x.cuda(), y.cuda()
                if mode == "native": original_module.validation_step(module, batch, i)
                else: module.validation_step(batch, i)
        if mode == "native": original_module.on_validation_epoch_end(module)
        else: module.on_validation_epoch_end()
        torch.cuda.synchronize()
        row = dict(mode=mode, seconds=time.perf_counter()-started,
                   stats=copy.deepcopy(module._validation_stats),
                   hits=getattr(module, "reference_cache_hits", None), misses=getattr(module, "reference_cache_misses", None))
        runs.append(row)
        print(f"Validation audit {mode}: {row['seconds']:.2f}s; hits={row['hits']}, misses={row['misses']}", flush=True)
    maximum = max(abs(runs[0]["stats"][t][key]-r["stats"][t][key])
                  for r in runs[1:] for t in runs[0]["stats"] for key in runs[0]["stats"][t])
    if maximum != 0 or runs[-1]["misses"] != 0 or runs[-1]["hits"] != len(val_data):
        raise RuntimeError(f"Native/cache mismatch: {maximum}")
    del module
    import gc
    gc.collect(); torch.cuda.empty_cache()

    # A short actual Lightning training/validation cycle on a DISPOSABLE model,
    # with real pairs and the saved optimizer moments. Formal files untouched.
    module = construct()
    train_options = copy.deepcopy(options); train_options.dataset_split = "train"
    train_data = shared.AdaIRTrainDataset(train_options)
    pools = {task: [i for i, sample in enumerate(train_data.sample_ids) if sample["de_type"] == task]
             for task in (1, 3, 4, 5, 6)}
    chosen = [pools[(1, 3, 4, 5, 6)[i % 5]][i // 5] for i in range(24)]
    train_loader = DataLoader(Subset(train_data, chosen), batch_size=8, num_workers=2)

    class RestoreOptimizer(pl.Callback):
        def on_train_start(self, trainer, model):
            trainer.optimizers[0].load_state_dict(saved["optimizer_states"][0])
            trainer.lr_scheduler_configs[0].scheduler.load_state_dict(saved["lr_schedulers"][0])
            torch.cuda.reset_peak_memory_stats()

    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=1,
                         precision="bf16-mixed", accumulate_grad_batches=1,
                         deterministic="warn", benchmark=False, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                         num_sanity_val_steps=0, callbacks=[RestoreOptimizer()], log_every_n_steps=1)
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    counts = sum(v["count"] for v in module._validation_stats.values())
    if counts != len(val_data) or trainer.global_step != 3:
        raise RuntimeError(f"Incomplete sandbox cycle: {counts} validation samples, {trainer.global_step} steps")
    report = dict(native_cold_warm=runs, maximum_metric_difference=maximum,
                  sandbox=dict(disposable_optimizer_updates=trainer.global_step, validation_samples=counts,
                               cache_hits=module.reference_cache_hits, cache_misses=module.reference_cache_misses,
                               peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                               peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20),
                  source_checkpoint_sha256=before, source_unchanged=file_hash(cfg["source_checkpoint"]) == before,
                  formal_training_started=False, formal_checkpoint_written=False)
    if not report["source_unchanged"]:
        raise RuntimeError("Formal source checkpoint changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k:v for k,v in report.items() if k != "native_cold_warm"}, indent=2), flush=True)
    shared.AdaIRExperiment, shared.AdaIRTrainDataset = original_module, original_data


if __name__ == "__main__":
    main()
