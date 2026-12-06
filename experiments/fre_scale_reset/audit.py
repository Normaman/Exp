"""Read-only CPU/GPU initialization audit; never creates an optimizer."""
from collections import defaultdict
from pathlib import Path

import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets
from train_experiment import load_model_weights, batch_ssim
from utils.dataset_utils import TASK_NAMES
from .model import AdaIR, ARMS, initialization_record, optimizer_groups


def raw_statistics(value):
    value = value.detach().float()
    if not torch.isfinite(value).all():
        raise RuntimeError("Nonfinite UNCLAMPED network output")
    return dict(raw_rms=float(value.square().mean().sqrt()),
                outside_01_fraction=float(((value < 0) | (value > 1)).float().mean()))


def assert_safe_raw_statistics(stats):
    # Numerical-catastrophe check, NOT a small-regression performance veto.
    # It would have caught v1's RGB RMS 38--78 and ~99% clipped pixels.
    if stats["raw_rms"] > 10 or stats["outside_01_fraction"] > .95:
        raise RuntimeError("Catastrophic initial output amplitude; formal optimization must not start")


@torch.inference_mode()
def audit_initialization(cfg, device="cpu", per_task=2, full=False):
    if not full and per_task < 1:
        raise ValueError("Positive audit sample count required")
    device = torch.device(device)
    if device.type == "cuda":
        from experiments.local_band_transfer_v2.run import check_gpu_idle
        check_gpu_idle()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = load_model_weights(Path(cfg["init_ckpt"]))
    source = Source().eval().to(device)
    source.load_state_dict(state,strict=True)
    train,val = datasets(cfg)
    selected,counts = [],defaultdict(int)
    for index,sample in enumerate(val.base.sample_ids):
        task = sample["de_type"]
        if full or counts[task] < per_task:
            selected.append(index);counts[task] += 1
    if set(counts) != {1,3,4,5,6}:
        raise RuntimeError("Initialization audit must cover five tasks")
    net = AdaIR(configuration="fre_scale_reset_A",source_state=state,reset_seed=cfg["seed"]).eval().to(device)
    optimizer_groups(net,cfg["backbone_lr"],cfg["retained_lr"],cfg["new_lr"])
    records = {"A":initialization_record(net)}
    stats = defaultdict(lambda:defaultdict(list))
    stages = {}
    def capture(label,level):
        def hook(module,inputs,output):
            stages[f"{label}_fre{level}_input_rms"] = float(inputs[1].float().square().mean().sqrt())
            stages[f"{label}_fre{level}_output_rms"] = float(output.float().square().mean().sqrt())
        return hook
    handles = [getattr(model,f"fre{level}").register_forward_hook(capture(label,level))
        for label,model in (("source",source),("candidate",net)) for level in (1,2,3)]
    examples,expected = [],[]
    try:
        for number,index in enumerate(selected,1):
            metadata,x,y = val[index]
            task = TASK_NAMES[int(metadata[1])]
            x,y = x[None].to(device),y[None].to(device)
            with torch.autocast(device_type=device.type,enabled=False):
                baseline = source(x.float())
                prediction = net(x.float())
            for label,output in (("source",baseline),("candidate",prediction)):
                values = raw_statistics(output)
                if label == "candidate":
                    assert_safe_raw_statistics(values)
                clipped = output.float().clamp(0,1)
                values.update(psnr=float(-10*(clipped-y.float()).square().mean().clamp_min(1e-12).log10()),
                    ssim=float(batch_ssim(clipped,y.float())[0]))
                for key,value in values.items():
                    stats[task][label+"_"+key].append(value)
            for key,value in stages.items():
                stats[task][key].append(value)
            if len(examples) < 2:
                examples.append(x.cpu());expected.append(prediction.cpu())
            if number % 25 == 0 or number == len(selected):
                print(f"READ-ONLY INITIAL AUDIT {number}/{len(selected)}; NO optimizer updates",flush=True)
    finally:
        for handle in handles:
            handle.remove()
    del source,net
    equality = {"A":0.}
    for arm in ("B","C"):
        net = AdaIR(configuration="fre_scale_reset_"+arm,source_state=state,reset_seed=cfg["seed"]).eval().to(device)
        optimizer_groups(net,cfg["backbone_lr"],cfg["retained_lr"],cfg["new_lr"])
        records[arm] = initialization_record(net)
        if any(records[arm][key] != records["A"][key] for key in ("non_fre_sha256","preserved_skip_sha256")):
            raise RuntimeError("Unequal shared backbone/interface")
        if arm == "C" and records[arm]["reset_fre_sha256"] != records["B"]["reset_fre_sha256"]:
            raise RuntimeError("Unequal B/C internal initialization")
        with torch.autocast(device_type=device.type,enabled=False):
            equality[arm] = max(float((net(x.to(device)).cpu()-target).abs().max()) for x,target in zip(examples,expected))
        if equality[arm] > 1e-6:
            raise RuntimeError("Unequal A/B/C initial output")
        del net
    tasks = {}
    for task,values in stats.items():
        row = {key:sum(value)/len(value) for key,value in values.items()}
        row.update(count=len(values["candidate_psnr"]),delta_psnr=row["candidate_psnr"]-row["source_psnr"])
        tasks[task] = row
    return dict(kind="initialization only; NO training/fitting",device=str(device),full_validation=full,
        train_unique=len(train),validation_total=len(val),audited_images=len(selected),tasks=tasks,
        macro_delta_psnr=sum(row["delta_psnr"] for row in tasks.values())/5,
        initializations=records,max_abs_output_difference=equality,
        note="A evaluated against source; B/C share its initial output, verified on two inputs. This is not method effectiveness.")
