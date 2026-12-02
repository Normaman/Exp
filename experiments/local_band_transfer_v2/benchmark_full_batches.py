"""Disposable full-backbone batch4+4 versus batch8 benchmark on real train pairs.

No formal checkpoint/config/log changes. Each case runs in a fresh process;
all optimizer updates are discarded. Does not benchmark a complete epoch.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .continue_run import file_hash, torch_load
from .run import ROOT, check_gpu_idle

PLANS = {"batch4": (4, 4), "batch8": (8,)}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--case", choices=PLANS)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--updates", type=int, default=8)
    return p


def sandbox(args, cfg, checkpoint):
    import torch
    import torch.nn.functional as F
    import lightning.pytorch as pl
    import train_experiment as shared
    from utils.model_factory import build_model
    from utils.cart_backbone_scope import is_cart_main_backbone_parameter
    from .unfreeze_run import command
    from .unfreeze_train import audit_encoder_gradients

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    pl.seed_everything(cfg["source_recipe"]["seed"], workers=True)
    saved = torch_load(checkpoint)
    if (saved["hyper_parameters"]["cart_backbone_scope"] != "all" or
            saved["hyper_parameters"]["model_variant"] != cfg["model_variant"]):
        raise RuntimeError("Benchmark must use the ACTUAL full-unfreeze checkpoint")
    # Deterministic real five-task crops, resident on GPU during timing. This
    # excludes loading/augmentation overhead and is not an end-to-end claim.
    opts = shared.build_parser().parse_args(command(cfg, args.config)[6:])
    opts.dataset_split = "train"
    dataset = shared.AdaIRTrainDataset(opts)
    task_ids = (1, 3, 4, 5, 6, 1, 3, 4)
    pools = {task: [i for i, sample in enumerate(dataset.sample_ids) if sample["de_type"] == task]
             for task in set(task_ids)}
    used = dict.fromkeys(pools, 0)
    pairs = []
    for task in task_ids:
        i = pools[task][used[task]]; used[task] += 1
        _, x, y = dataset[i]
        pairs.append((x, y))
    x = torch.stack([a for a, _ in pairs]).cuda()
    target = torch.stack([b for _, b in pairs]).cuda()
    model = build_model(cfg["model_variant"], decoder=True)
    model.load_state_dict({k.removeprefix("net."): v for k, v in saved["state_dict"].items()}, strict=True)
    model = model.cuda().train()
    buckets = dict(frequency_shared=[], new_modules=[], main_backbone=[])
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not model.is_permanently_frozen_parameter(name))
        group = ("new_modules" if model.is_adapter_parameter(name) else
                 "main_backbone" if is_cart_main_backbone_parameter(name) else "frequency_shared")
        buckets[group].append(parameter)
    optimizer = torch.optim.AdamW([dict(params=v, name=k, lr=5e-6) for k, v in buckets.items()])
    if [len(g["params"]) for g in optimizer.param_groups] != [len(g["params"]) for g in saved["optimizer_states"][0]["param_groups"]]:
        raise RuntimeError("Native optimizer group membership changed")
    optimizer.load_state_dict(saved["optimizer_states"][0])
    source_epoch = saved["epoch"] + 1
    del saved, dataset, pairs
    gc.collect()
    plan = PLANS[args.case]
    losses = []

    def update(check_gradients=False):
        optimizer.zero_grad(set_to_none=True)
        offset = 0
        for count in plan:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                restored = model(x[offset:offset+count])
                loss = F.l1_loss(restored, target[offset:offset+count]) * count / 8
            loss.backward()
            losses.append(loss.detach())
            offset += count
        if check_gradients:
            audit_encoder_gradients(model)
        optimizer.step()

    torch.cuda.reset_peak_memory_stats()
    for i in range(args.warmup):
        update(check_gradients=i == 0)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.updates):
        update()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if not all(bool(torch.isfinite(v)) for v in losses):
        raise RuntimeError("Nonfinite benchmark loss")
    if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
        raise RuntimeError("Nonfinite benchmark gradient")
    free, total = torch.cuda.mem_get_info()
    return dict(status="ok", case=args.case, source_completed_epochs=source_epoch,
        microbatches=list(plan), effective_batch=8, patch=cfg["source_recipe"]["patch_size"],
        precision="bf16-mixed", backbone_scope="all", real_five_task_crops=True,
        measured_updates=args.updates, disposable_updates=args.warmup+args.updates,
        images_per_second=8*args.updates/seconds, seconds_per_update=seconds/args.updates,
        peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
        device_free_after_MiB=free/2**20, device_total_MiB=total/2**20,
        reference_model_on_gpu=False, full_epoch_estimate=False,
        formal_training_started=False, formal_checkpoint_written=False)


def main():
    args = parser().parse_args()
    if args.warmup < 1 or args.updates < 1:
        raise ValueError("Positive warmup/update budgets required")
    cfg = json.loads(args.config.read_text())
    if not cfg.get("full_unfreeze") or cfg["source_recipe"]["backbone_scope"] != "all":
        raise RuntimeError("Expected current full-backbone configuration")
    checkpoint = Path(cfg["checkpoint_directory"]) / "last.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError("Benchmark needs at least one completed full-unfreeze epoch")
    check_gpu_idle()
    if args.case:
        try:
            result = sandbox(args, cfg, checkpoint)
        except Exception as exc:
            import torch
            if not isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            result = dict(status="out_of_memory", case=args.case, microbatches=list(PLANS[args.case]),
                message=str(exc)[:1200], peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                formal_training_started=False, formal_checkpoint_written=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(result), flush=True)
        return
    digest = file_hash(checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for case in PLANS:
        target = args.output / f"{case}.json"
        argv = [sys.executable, "-u", "-m", "experiments.local_band_transfer_v2.benchmark_full_batches",
            "--config", str(args.config), "--output", str(target), "--case", case,
            "--warmup", str(args.warmup), "--updates", str(args.updates)]
        subprocess.run(argv, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"), check=True)
        results.append(json.loads(target.read_text()))
    if file_hash(checkpoint) != digest:
        raise RuntimeError("Formal checkpoint changed during benchmark")
    summary = dict(source_checkpoint=str(checkpoint), source_sha256=digest,
        source_unchanged=True, benchmark_sha256=file_hash(__file__), results=results,
        caveat="Compute-only disposable real-pair updates; excludes data loading, Lightning, validation and checkpoint I/O")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
