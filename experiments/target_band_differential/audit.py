"""Read-only CPU check on real paired validation crops; no optimizer."""
from collections import defaultdict
from pathlib import Path

import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets
from train_experiment import load_model_weights,batch_ssim
from utils.dataset_utils import TASK_NAMES
from .model import AdaIR,optimizer_groups,initialization_record


def raw_statistics(value):
    value = value.detach().float()
    if not torch.isfinite(value).all():
        raise RuntimeError("Nonfinite UNCLAMPED output")
    return dict(raw_rms=float(value.square().mean().sqrt()),
        outside_01_fraction=float(((value < 0) | (value > 1)).float().mean()))


def assert_safe_raw_statistics(values):
    if values["raw_rms"] > 10 or values["outside_01_fraction"] > .95:
        raise RuntimeError("Catastrophic initialization amplitude; no optimization should start")


@torch.inference_mode()
def audit_initialization(cfg,per_task=1):
    if per_task < 1:
        raise ValueError("Positive audit sample count required")
    torch.set_num_threads(2)
    state = load_model_weights(Path(cfg["init_ckpt"]))
    source = Source().eval()
    source.load_state_dict(state,strict=True)
    torch.manual_seed(cfg["seed"])
    net = AdaIR(configuration="target_band_differential_"+cfg["arm"],source_state=state).eval()
    optimizer_groups(net,cfg["backbone_lr"],cfg["retained_lr"],cfg["new_lr"])
    _,val = datasets(cfg)
    counts,stats = defaultdict(int),defaultdict(lambda:defaultdict(list))
    for index,row in enumerate(val.base.sample_ids):
        task = row["de_type"]
        if counts[task] >= per_task:
            continue
        counts[task] += 1
        _,image,target = val[index]
        image,target = image[None],target[None]
        with torch.autocast("cpu",enabled=False):
            baseline,prediction = source(image.float()),net(image.float())
        for label,value in (("source",baseline),("candidate",prediction)):
            measures = raw_statistics(value)
            if label == "candidate":
                assert_safe_raw_statistics(measures)
            pred = value.clamp(0,1)
            measures.update(psnr=float(-10*(pred-target).square().mean().clamp_min(1e-12).log10()),
                ssim=float(batch_ssim(pred,target)[0]))
            for key,value in measures.items():
                stats[TASK_NAMES[task]][label+"_"+key].append(value)
        print(f"CPU INITIAL AUDIT {sum(counts.values())}/{5*per_task}; NO training",flush=True)
        if len(counts) == 5 and min(counts.values()) >= per_task:
            break
    if set(counts) != {1,3,4,5,6}:
        raise RuntimeError("Incomplete five-task audit")
    tasks = {}
    for task,values in stats.items():
        item = {key:sum(value)/len(value) for key,value in values.items()}
        item.update(count=len(values["candidate_psnr"]),delta_psnr=item["candidate_psnr"]-item["source_psnr"])
        tasks[task] = item
    return dict(kind="initialization only, NOT mechanism effectiveness",images=sum(counts.values()),tasks=tasks,
        macro_delta_psnr=sum(v["delta_psnr"] for v in tasks.values())/5,initialization=initialization_record(net))
