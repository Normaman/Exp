"""Bounded functional migration, separate from the 50 formal training epochs.

Only new recovery-core parameters are fitted. Neither teacher weights nor
ground-truth RGB are used as a fitting target: targets are the source network's
outputs. Held-out GT is used for checkpoint selection/reporting only.
"""
from __future__ import annotations
import json
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets, identity
from experiments.afr_fre.resume_safe import SnapshotSampler
from train_experiment import load_model_weights, batch_ssim
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR, optimizer_groups
from .run import directories


def save_weights(path, model, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(dict(state_dict={"net."+n:v.detach().cpu() for n,v in model.state_dict().items()}, **metadata), temporary)
    temporary.replace(path)


@torch.no_grad()
def audit(model, teacher, loader, baseline=None):
    from collections import defaultdict
    stats = defaultdict(lambda: dict(count=0, psnr=0., ssim=0., base_psnr=0., base_ssim=0.))
    model.eval()
    teacher.eval()
    cache = {} if baseline is None else baseline
    for metadata, image, target in loader:
        image, target = image.cuda(), target.cuda()
        task, key = int(metadata[1][0]), str(metadata[2][0])
        def metrics(pred):
            pred = pred.float().clamp(0,1)
            psnr = float(-10*(pred-target).square().mean().clamp_min(1e-12).log10())
            return psnr, float(batch_ssim(pred,target)[0])
        with torch.autocast("cuda", enabled=False):
            if key not in cache:
                cache[key] = metrics(teacher(image.float()))
            psnr, ssim = metrics(model(image.float()))
        bp, bs = cache[key]
        row = stats[task]
        for k,v in dict(count=1,psnr=psnr,ssim=ssim,base_psnr=bp,base_ssim=bs).items():
            row[k] += v
    tasks = {}
    for task, row in stats.items():
        n = row["count"]
        tasks[TASK_NAMES[task]] = {**{k:v/n for k,v in row.items() if k!="count"},
            "count":n, "delta_psnr":(row["psnr"]-row["base_psnr"])/n}
    if set(stats) != {1,3,4,5,6}:
        raise RuntimeError("Incomplete initialization audit")
    return dict(tasks=tasks, macro_delta_psnr=sum(r["delta_psnr"] for r in tasks.values())/5,
                worst_delta=min(r["delta_psnr"] for r in tasks.values())), cache


def prepare(cfg):
    results, _ = directories(cfg)
    directory = results/"preparation"
    path, report_path = directory/"prepared.pt", directory/"report.json"
    fingerprint = identity(cfg)
    if path.exists():
        saved = torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        if saved.get("recipe_sha256") != fingerprint:
            raise RuntimeError("Prepared state has different recipe")
        if not report_path.exists() or json.loads(report_path.read_text()).get("prepared_sha256") != file_digest(path):
            raise RuntimeError("Incomplete/unverified preparation artifact")
        if json.loads(report_path.read_text()).get("complete"):
            return path
        print("Interrupted migration: restarting the explicitly bounded preparation from its source",flush=True)
    state = load_model_weights(Path(cfg["init_ckpt"]))
    torch.manual_seed(cfg["seed"])
    model = AdaIR(configuration="cross_band_kernel_"+cfg["arm"],source_state=state).cuda()
    teacher = Source().cuda().eval().requires_grad_(False)
    teacher.load_state_dict(state,strict=True)
    del state
    train, validation = datasets(cfg)
    loader = DataLoader(validation,batch_size=1,num_workers=cfg["num_workers"],pin_memory=True,
                        persistent_workers=cfg["num_workers"]>0)
    history, cache = [], None
    start = time.monotonic()
    score, cache = audit(model,teacher,loader,cache)
    history.append(dict(fit_update=0, **score))
    print("ZERO-STEP REPLACEMENT AUDIT: "+json.dumps(history[-1]),flush=True)
    best, selected = score["macro_delta_psnr"], 0
    save_weights(path,model,recipe_sha256=fingerprint,selected_fit_update=0)
    def report(complete=False):
        atomic_json(report_path,dict(recipe_sha256=fingerprint,kind="functional migration, NOT method performance",
            complete=complete,fit_limit=cfg["fit_updates"],selected_fit_update=selected,history=history,
            elapsed_seconds=time.monotonic()-start,prepared_sha256=file_digest(path),
            criterion="maximum five-family validation mean PSNR; per-task regressions reported, no endless gate"))
    report()
    if cfg["fit_updates"]:
        groups = optimizer_groups(model,cfg["backbone_lr"],cfg["retained_lr"],cfg["fit_lr"],fitting=True)
        optimizer = torch.optim.AdamW(groups,betas=(.9,.999),weight_decay=0.)
        sampler = SnapshotSampler(train.base.sample_ids,
            cfg["fit_updates"]*cfg["batch_size"]*cfg["accumulate"],cfg["seed"]+910000)
        fitting = DataLoader(train,batch_size=cfg["batch_size"],sampler=sampler,
            num_workers=cfg["num_workers"],pin_memory=True,persistent_workers=cfg["num_workers"]>0)
        source_stages, student_stages = {}, {}
        hooks = []
        def capture(store, index):
            def hook(module, inputs, output):
                store[index] = output
            return hook
        for i in (1,2,3):
            hooks += [getattr(teacher,f"fre{i}").register_forward_hook(capture(source_stages,i)),
                      getattr(model,f"fre{i}").register_forward_hook(capture(student_stages,i))]
        # The inherited stage checkpointing keeps input-gradient activations
        # bounded even when surrounding backbone parameters are frozen.
        model.train()
        optimizer.zero_grad(set_to_none=True)
        try:
            for batch_index, (_,image,_) in enumerate(fitting):
                image = image.cuda(non_blocking=True)
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16,enabled=cfg["precision"]=="bf16-mixed"):
                    target = teacher(image)
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=cfg["precision"]=="bf16-mixed"):
                    prediction = model(image)
                    rgb = (prediction.float()-target.float()).abs().mean()
                    stage = sum((student_stages[i].float()-source_stages[i].float()).abs().mean() /
                                source_stages[i].float().abs().mean().clamp_min(.01) for i in (1,2,3))/3
                    loss = rgb + .05*stage
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite migration loss")
                (loss/cfg["accumulate"]).backward()
                if (batch_index+1)%cfg["accumulate"]:
                    continue
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
                update = (batch_index+1)//cfg["accumulate"]
                if update%32==0:
                    print(f"MIGRATION {update}/{cfg['fit_updates']}; RGB={float(rgb.detach()):.6f}; "
                          f"normalized_stages={float(stage.detach()):.6f}",flush=True)
                source_stages.clear(); student_stages.clear()
                if update%cfg["fit_eval_interval"]==0 or update==cfg["fit_updates"]:
                    score, cache = audit(model,teacher,loader,cache)
                    history.append(dict(fit_update=update,**score))
                    if score["macro_delta_psnr"] > best:
                        best, selected = score["macro_delta_psnr"], update
                        save_weights(path,model,recipe_sha256=fingerprint,selected_fit_update=selected)
                    report()
                    print("BOUNDED MIGRATION AUDIT: "+json.dumps(history[-1]),flush=True)
                    model.train()
        finally:
            for hook in hooks:
                hook.remove()
    report(complete=True)
    print(f"Selected fit update {selected}; remaining per-task replacement damage is in {report_path}. "
          "Formal optimization starts fresh at phase epoch1; this recovery is NOT an innovation gain.",flush=True)
    return path
