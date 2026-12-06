"""One bounded FIXED-Haar migration shared by ALL subsequent ablation arms."""
from pathlib import Path
import json
import time

import torch
from torch.utils.data import DataLoader

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets,identity
from experiments.afr_fre.resume_safe import SnapshotSampler
from experiments.cross_band_kernel.prepare import audit,save_weights
from train_experiment import load_model_weights
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR,optimizer_groups
from .operators import ARMS
from .run import common_configuration,common_directory


@torch.no_grad()
def verify_equal_starts(cfg,path,validation):
    state = load_model_weights(path)
    examples,counts = [],{}
    for metadata,image,target in validation:
        task = int(metadata[1][0])
        if counts.get(task,0)<2:
            examples.append((task,image));counts[task]=counts.get(task,0)+1
        if len(counts)==5 and min(counts.values())==2:
            break
    if len(examples)!=10:
        raise RuntimeError("Need two real initialization crops per family")
    control = AdaIR(configuration="lifting_recovery_fixed").cuda().eval()
    control.load_common(state)
    with torch.autocast("cuda",enabled=False):
        expected = [control(image.cuda().float()).cpu() for _,image in examples]
    del control
    record = {}
    for arm in ARMS:
        model = AdaIR(configuration="lifting_recovery_"+arm).cuda().eval()
        model.load_common(state)
        differences = []
        with torch.autocast("cuda",enabled=False):
            for (_,image),baseline in zip(examples,expected):
                prediction = model(image.cuda().float()).cpu()
                differences.append(float((prediction-baseline).abs().max()))
        record[arm] = max(differences)
        if record[arm]>1e-6:
            raise RuntimeError(f"Unequal common initial outputs: {arm} {record[arm]}")
        del model
    return dict(status="passed",precision="FP32_no_TF32",images=10,max_abs_difference=record,
                note="Arm equivalence, NOT equivalence to the original source or proof of recovery quality")


def prepare(cfg):
    cfg = common_configuration(cfg)
    fingerprint = identity(cfg)
    directory = common_directory(cfg)
    path,report_path = directory/"prepared.pt",directory/"report.json"
    if path.exists():
        saved = torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        if saved.get("recipe_sha256")!=fingerprint:
            raise RuntimeError("Shared preparation recipe changed")
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        if report.get("prepared_sha256")!=file_digest(path):
            raise RuntimeError("Shared preparation artifact/report mismatch")
        if report.get("complete") and report.get("common_start",{}).get("status")=="passed":
            return path
        print("Interrupted shared migration: restart bounded preparation from source",flush=True)
    state = load_model_weights(Path(cfg["init_ckpt"]))
    torch.manual_seed(cfg["seed"])
    model = AdaIR(configuration="lifting_recovery_fixed",source_state=state).cuda()
    teacher = Source().cuda().eval().requires_grad_(False)
    teacher.load_state_dict(state,strict=True)
    del state
    train,val = datasets(cfg)
    validation = DataLoader(val,batch_size=1,num_workers=cfg["num_workers"],pin_memory=True,
                            persistent_workers=cfg["num_workers"]>0)
    history,cache = [],None
    started = time.monotonic()
    score,cache = audit(model,teacher,validation,cache)
    history.append(dict(fit_update=0,**score))
    print("ZERO-STEP SHARED REPLACEMENT AUDIT: "+json.dumps(history[-1]),flush=True)
    best,selected = score["macro_delta_psnr"],0
    save_weights(path,model,recipe_sha256=fingerprint,selected_fit_update=selected)
    def report(complete=False,common_start=None):
        atomic_json(report_path,dict(recipe_sha256=fingerprint,complete=complete,
            fit_limit=cfg["fit_updates"],selected_fit_update=selected,history=history,
            prepared_sha256=file_digest(path),common_start=common_start,
            elapsed_seconds=time.monotonic()-started,
            note="Common source-output fitting on TRAIN inputs only; no GT fitting loss. "
                 "No old recovery branch retained; report residual migration damage separately. "
                 "Selected by five-family mean validation PSNR; fitting is bounded, not run to a pass threshold."))
    report()
    if cfg["fit_updates"]:
        optimizer = torch.optim.AdamW(optimizer_groups(model,cfg["backbone_lr"],cfg["retained_lr"],cfg["fit_lr"],fitting=True),
                                      betas=(.9,.999),weight_decay=0.)
        sampler = SnapshotSampler(train.base.sample_ids,cfg["fit_updates"]*cfg["batch_size"]*cfg["accumulate"],
                                  cfg["seed"]+910000)
        loader = DataLoader(train,batch_size=cfg["batch_size"],sampler=sampler,
            num_workers=cfg["num_workers"],pin_memory=True,persistent_workers=cfg["num_workers"]>0)
        source_stages,student_stages = {},{}
        def capture(store,index):
            def hook(module,inputs,output):store[index]=output
            return hook
        hooks = []
        for i in (1,2,3):
            hooks += [getattr(teacher,f"fre{i}").register_forward_hook(capture(source_stages,i)),
                      getattr(model,f"fre{i}").register_forward_hook(capture(student_stages,i))]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        try:
            for batch_index,(_,image,_) in enumerate(loader):
                image = image.cuda(non_blocking=True)
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16,enabled=cfg["precision"]=="bf16-mixed"):
                    target = teacher(image)
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=cfg["precision"]=="bf16-mixed"):
                    prediction = model(image)
                    rgb = (prediction.float()-target.float()).abs().mean()
                    stage = sum((student_stages[i].float()-source_stages[i].float()).abs().mean()/
                        source_stages[i].float().abs().mean().clamp_min(.01) for i in (1,2,3))/3
                    loss = rgb+.05*stage
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite common migration loss")
                (loss/cfg["accumulate"]).backward()
                if (batch_index+1)%cfg["accumulate"]:
                    continue
                optimizer.step();optimizer.zero_grad(set_to_none=True)
                update = (batch_index+1)//cfg["accumulate"]
                source_stages.clear();student_stages.clear()
                if update%32==0:
                    print(f"COMMON FIXED-HAAR FIT {update}/{cfg['fit_updates']}; "
                          f"RGB={float(rgb.detach()):.6f}; normalized_stages={float(stage.detach()):.6f}",flush=True)
                if update%cfg["fit_eval_interval"]==0 or update==cfg["fit_updates"]:
                    score,cache = audit(model,teacher,validation,cache)
                    history.append(dict(fit_update=update,**score))
                    if score["macro_delta_psnr"]>best:
                        best,selected = score["macro_delta_psnr"],update
                        save_weights(path,model,recipe_sha256=fingerprint,selected_fit_update=selected)
                    report()
                    print("SHARED MIGRATION AUDIT: "+json.dumps(history[-1]),flush=True)
                    model.train()
        finally:
            for hook in hooks:hook.remove()
    # Free fitted model/teacher before verifying the selected (not last) state.
    del model,teacher
    common_start = verify_equal_starts(cfg,path,validation)
    report(complete=True,common_start=common_start)
    print("VERIFIED COMMON START: "+json.dumps(common_start),flush=True)
    return path
