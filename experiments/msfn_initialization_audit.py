"""Inference-only FFN replacement audit on the original checkpoint-selection holdout.

No optimizer, backward pass, training data updates or checkpoint writes. Epoch1
has logs only: it is never reconstructed from the available epoch15 checkpoint.
Feature comparisons include native inputs AND the same initial-control inputs.
This file is outside official_msfn so completed suite fingerprints stay intact.
"""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.official_msfn.model import AdaIR, ARMS
from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def select_indices(samples, tasks, maximum, seed):
    """Hash-order scenes, not directory enumeration; zero means the full holdout."""
    selected = []
    for task in tasks:
        indices = [i for i, sample in enumerate(samples) if sample["de_type"] == task]
        indices.sort(key=lambda i: hashlib.sha256(
            f"{seed}:{samples[i]['clean_id']}".encode()).digest())
        selected.extend(indices[:maximum] if maximum else indices)
    return selected


def tensor_comparison(value, reference):
    value, reference = value.float().flatten(), reference.float().flatten()
    error = value - reference
    rms = lambda x: x.square().mean().sqrt()
    return dict(relative_l2=float(error.norm() / reference.norm().clamp_min(1e-12)),
                cosine=float(F.cosine_similarity(value[None], reference[None], dim=1)[0]),
                rms_ratio=float(rms(value) / rms(reference).clamp_min(1e-12)),
                error_rms=float(rms(error)), reference_rms=float(rms(reference)))


def capture_forward(model, image):
    features, handles = {}, []

    def save(key):
        def hook(module, inputs, output):
            features[key] = output.detach().float()
        return hook

    for i in model.replaced_indices:
        block = model.refinement[i]
        handles.append(block.norm2.register_forward_hook(save((i, "ffn_input"))))
        handles.append(block.ffn.register_forward_hook(save((i, "ffn_output"))))
        handles.append(block.register_forward_hook(save((i, "block_output"))))
    try:
        output = model(image)
    finally:
        for handle in handles:
            handle.remove()
    return output, features


def bypass_forward(model, image):
    handles = [model.refinement[i].ffn.register_forward_hook(
        lambda module, inputs, output: torch.zeros_like(output)) for i in model.replaced_indices]
    try:
        return model(image)
    finally:
        for handle in handles:
            handle.remove()


def model_state(path):
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    state = payload.get("state_dict", payload)
    return {name.removeprefix("net."): value for name, value in state.items()}


def historical_rows(suite, tasks, names):
    rows = []
    for job in suite["jobs"]:
        for path in sorted((ROOT / "experiment_logs" / job["run_name"]).glob("version_*/metrics.csv")):
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    if not row.get("val_score"):
                        continue
                    for task in tasks:
                        name = names[task]
                        rows.append(dict(arm=job["arm"], epoch_completed=int(float(row["epoch"])) + 1,
                            task=name, psnr=float(row[f"val_psnr_{name}"]),
                            delta_official=float(row[f"val_delta_psnr_{name}"]),
                            source="historical full-holdout validation log; no epoch1 weights retained"))
    return rows


def save_summaries(output, rows, features):
    groups = defaultdict(list)
    indexed = {(r["model"], r["sample"]): r for r in rows}
    for row in rows:
        groups[row["model"], row["task"]].append(row)
    summaries = []
    for (model, task), records in sorted(groups.items()):
        deltas = [r["psnr"] - indexed["control_init", r["sample"]]["psnr"] for r in records]
        official = [r["psnr"] - indexed["official_init", r["sample"]]["psnr"] for r in records]
        trained = [r["psnr"] - indexed["control_epoch15", r["sample"]]["psnr"] for r in records]
        summaries.append(dict(model=model, task=task, count=len(records),
            psnr=float(np.mean([r["psnr"] for r in records])),
            ssim=float(np.mean([r["ssim"] for r in records])),
            delta_initial_control=float(np.mean(deltas)), delta_official=float(np.mean(official)),
            delta_trained_control=float(np.mean(trained)),
            losses_to_initial_control=sum(d < -1e-6 for d in deltas)))
    write_csv(output / "summary.csv", summaries)
    fgroups = defaultdict(list)
    for row in features:
        fgroups[row["model"], row["task"], row["block"], row["comparison"]].append(row)
    fsummaries = []
    for (model, task, block, comparison), records in sorted(fgroups.items()):
        fsummaries.append(dict(model=model, task=task, block=block, comparison=comparison,
            count=len(records), **{key: float(np.mean([r[key] for r in records])) for key in
            ("relative_l2", "cosine", "rms_ratio", "error_rms", "reference_rms")}))
    write_csv(output / "feature_summary.csv", fsummaries)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path,
        default=Path("experiment_results/official_msfn/official-msfn-v1-b2/suite_manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["denoise_15", "denoise_25", "denoise_50", "derain"])
    parser.add_argument("--max-per-task", type=int, default=0, help="0 uses all original validation samples")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("16-mixed", "32"), default="16-mixed")
    args = parser.parse_args()
    from train_experiment import build_parser, batch_ssim
    from utils.dataset_utils import AdaIRTrainDataset, TASK_NAMES, validation_group_key
    from experiments.official_msfn.run import ensure_gpu_idle
    if args.max_per_task < 0 or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Invalid sample selection")
    reverse = {name: task for task, name in TASK_NAMES.items()}
    if not set(args.tasks) <= set(reverse):
        raise ValueError("Unknown tasks")
    if args.device == "cuda":
        ensure_gpu_idle()
    elif args.precision != "32":
        raise ValueError("CPU requires --precision 32")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True  # Match the training entry point.
    suite = json.loads(args.suite.read_text())
    config = suite["configuration"]
    data_args = build_parser().parse_args([])
    data_args.seed, data_args.validation_fraction, data_args.patch_size = config["seed"], .1, config["patch_size"]
    data_args.dataset_split = "validation"
    dataset = AdaIRTrainDataset(data_args)
    tasks = [reverse[name] for name in args.tasks]
    indices = select_indices(dataset.sample_ids, tasks, args.max_per_task, config["seed"])
    if not indices:
        raise ValueError("Empty validation selection")
    official = Path(config["init_official"])
    if file_digest(official) != config["checkpoint_sha256"]:
        raise RuntimeError("Official initialization changed")
    checkpoint_paths = {}
    logs = historical_rows(suite, tasks, TASK_NAMES)
    for job in suite["jobs"]:
        path = ROOT / "experiment_checkpoints" / job["run_name"] / "last.ckpt"
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if payload["epoch"] != 14 or payload["global_step"] != 5760:
            raise RuntimeError("Expected the completed 15-epoch checkpoint")
        if payload["hyper_parameters"]["model_variant"] != f"cart_ablation_official_msfn_{job['arm']}":
            raise RuntimeError("Checkpoint arm mismatch")
        checkpoint_paths[job["arm"]] = path
        del payload
    samples = []
    for index in indices:
        sample = dataset.sample_ids[index]
        _, image, target = dataset[index]
        samples.append(dict(index=index, task=TASK_NAMES[sample["de_type"]],
            input=str(sample["clean_id"]), scene=str(validation_group_key(sample)),
            tensor_sha256=hashlib.sha256(image.numpy().tobytes() + target.numpy().tobytes()).hexdigest()))
    settings = dict(version=1, no_training=True, patch_size=config["patch_size"], seed=config["seed"],
        device=args.device, precision=args.precision, max_per_task=args.max_per_task,
        validation_fraction=.1, split="original checkpoint-selection holdout; exploratory, NOT independent test",
        epoch1="historical full-holdout logs only; no epoch1 weights or per-image features available",
        feature_reference="initial fixed-soft-band control; common-input FFNs evaluated on its normalized inputs",
        intervention="initial control with the two FFN outputs temporarily set to zero; no weight mutation",
        sources={str(p.relative_to(ROOT)): file_digest(p) for p in [Path(__file__),
                 *sorted((ROOT / "experiments/official_msfn").glob("*.py")),
                 ROOT / "experiments/rgb_msfn/operators.py", ROOT / "utils/dataset_utils.py"]},
        checkpoints={"official": file_digest(official),
                     **{arm: file_digest(path) for arm, path in checkpoint_paths.items()}},
        suite_sha256=file_digest(args.suite), samples=samples)
    if args.output.exists():
        raise FileExistsError("Choose a new audit directory; existing diagnostics are never overwritten")
    args.output.mkdir(parents=True)
    atomic_json(args.output / "settings.json", settings)
    write_csv(args.output / "historical_validation.csv", logs)
    device = torch.device(args.device)
    state = model_state(official)
    models = {}
    for arm in ARMS:
        torch.manual_seed(config["seed"])
        model = AdaIR(configuration=f"official_msfn_{arm}")
        model.load_state_dict(state, strict=False)
        models[f"{arm}_init"] = model.to(device).eval().requires_grad_(False)
        trained = AdaIR(configuration=f"official_msfn_{arm}")
        trained.load_state_dict(model_state(checkpoint_paths[arm]), strict=True)
        models[f"{arm}_epoch15"] = trained.to(device).eval().requires_grad_(False)
    reference = FrequencyAdaIR(configuration="original")
    reference.load_state_dict(state, strict=True)
    models["official_init"] = reference.to(device).eval().requires_grad_(False)
    del state
    metric_rows, feature_rows = [], []
    started = time.monotonic()

    def autocast():
        return (torch.autocast("cuda", dtype=torch.float16) if args.precision == "16-mixed"
                else nullcontext())

    def add_metrics(model_name, prediction, base, image, clean):
        clipped = prediction.float().clamp(0, 1)
        mse = (clipped - clean.float()).square().mean().clamp_min(1e-12)
        metric_rows.append(dict(**base, model=model_name, psnr=float(-10 * mse.log10()),
            ssim=float(batch_ssim(clipped, clean)[0]),
            raw_l1=float((prediction.float() - clean).abs().mean()),
            output_vs_initial_control_rms=float((prediction.float() - image).square().mean().sqrt())))

    for position, (index, sample) in enumerate(zip(indices, samples)):
        _, image, clean = dataset[index]
        image, clean = image[None].to(device), clean[None].to(device)
        base = dict(sample=sample["tensor_sha256"], task=sample["task"], input=sample["input"], scene=sample["scene"])
        with autocast():
            expected, control_features = capture_forward(models["control_init"], image)
            add_metrics("control_init", expected, base, expected, clean)
            for model_name, model in models.items():
                if model_name == "control_init":
                    continue
                if model_name == "official_init":
                    prediction = model(image)
                else:
                    prediction, native = capture_forward(model, image)
                    for i in model.replaced_indices:
                        for name in ("ffn_input", "ffn_output", "block_output"):
                            feature_rows.append(dict(**base, model=model_name, block=i,
                                comparison=f"native_{name}",
                                **tensor_comparison(native[i, name], control_features[i, name])))
                        # Identical normalized inputs isolate the operator from upstream drift.
                        common = model.refinement[i].ffn(control_features[i, "ffn_input"])
                        feature_rows.append(dict(**base, model=model_name, block=i,
                            comparison="same_input_ffn_output",
                            **tensor_comparison(common, control_features[i, "ffn_output"])))
                    del native
                add_metrics(model_name, prediction, base, expected, clean)
            bypassed = bypass_forward(models["control_init"], image)
            add_metrics("control_bypass_init", bypassed, base, expected, clean)
        boundary = position + 1 == len(samples) or samples[position + 1]["task"] != sample["task"]
        if boundary:
            write_csv(args.output / "per_image.csv", metric_rows)
            write_csv(args.output / "per_image_features.csv", feature_rows)
            save_summaries(args.output, metric_rows, feature_rows)
        if position % 10 == 0 or boundary:
            print(f"AUDIT {position+1}/{len(samples)} {sample['task']} elapsed={time.monotonic()-started:.1f}s", flush=True)
    # Verify that final checkpoint inference reproduces the logged absolute PSNR.
    checks = []
    summary = list(csv.DictReader((args.output / "summary.csv").open()))
    for row in summary:
        if not row["model"].endswith("_epoch15"):
            continue
        arm = row["model"].removesuffix("_epoch15")
        logged = next(r for r in logs if r["arm"] == arm and r["epoch_completed"] == 15 and r["task"] == row["task"])
        checks.append(dict(arm=arm, task=row["task"], audit_psnr=float(row["psnr"]),
            logged_full_psnr=logged["psnr"], difference=float(row["psnr"]) - logged["psnr"],
            directly_comparable=args.max_per_task == 0 and args.precision == config["precision"]))
    write_csv(args.output / "log_reproduction.csv", checks)
    atomic_json(args.output / "complete.json", dict(status="complete", no_training=True,
        num_samples=len(samples), models=8, elapsed_seconds=time.monotonic()-started,
        settings_sha256=protocol_digest(settings)))
    print(f"Reports: {args.output}", flush=True)


if __name__ == "__main__":
    main()
