"""Frozen-checkpoint spatial-path interventions and task-gradient diagnostics.

No optimizer, parameter update, training launch or checkpoint write. PSNR/SSIM
use fixed checkpoint-selection holdout crops (exploratory, NOT a new test set).
Gradients use separate training scenes and raw, unclamped L1 in eval mode.
Interventions measure reliance of this checkpoint, not the potential of a new
architecture. Negative task-gradient cosine is local evidence, not proof that
PCGrad or reweighting would improve restoration.

Example:
  python -m experiments.spatial_path_audit --ckpt PATH --output NEW_DIRECTORY
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import copy
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import time
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from experiments.context_spatial.model import AdaIR, ARMS, TARGET
from experiments.context_spatial.runtime import source_digest, training_data_digest
from experiments.official_msfn.data import EpochDataset
from net.model_original import Attention
from utils.dataset_utils import AdaIRTrainDataset, TASK_NAMES, validation_group_key
from utils.evaluation_progress import atomic_json, file_digest

ROOT = Path(__file__).resolve().parents[1]
MODES = ("native", "gamma_zero", "no_condition", "shuffled_condition")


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
    """Stable hash sampling, independent of filesystem enumeration."""
    result = []
    for task in tasks:
        indices = [i for i, sample in enumerate(samples) if sample["de_type"] == task]
        indices.sort(key=lambda i: hashlib.sha256(
            f"{seed}:{samples[i]['clean_id']}".encode()).digest())
        if not indices:
            raise ValueError(f"No samples for task {task}")
        result.extend(indices[:maximum] if maximum else indices)
    return result


def shuffle_donors(records):
    """Fixed within-task cyclic derangement; never substitute the same image."""
    groups, donors = defaultdict(list), {}
    for record in records:
        groups[record["task"]].append(record["index"])
    for indices in groups.values():
        for position, index in enumerate(indices):
            donors[index] = indices[(position + 1) % len(indices)] if len(indices) > 1 else None
    return donors


@contextmanager
def intervention(layer, mode, donor=None):
    """Temporary call changes only; restore hooks/methods even after errors."""
    if layer.training or layer.mode not in {"local", "context"}:
        raise ValueError("Audit requires an eval-mode local/context spatial layer")
    if mode not in MODES:
        raise ValueError(mode)
    handle = None
    had_forward, had_attend = "forward" in layer.__dict__, "_attend" in layer.__dict__
    old_forward, old_attend = layer.forward, layer._attend
    try:
        if mode == "gamma_zero":
            # Exact original channel computation, not a subtraction of rounded
            # mixed outputs. No mutation of the learned gamma parameter.
            layer.forward = MethodType(lambda self, x, context=None: Attention.forward(self, x), layer)
        elif mode == "no_condition":
            def attend(self, q, k, v, cq, ck, valid):
                # Zero normalized conditional embeddings make the existing
                # implementation's conditional logit term exactly zero.
                return old_attend(q, k, v, torch.zeros_like(cq), torch.zeros_like(ck), valid)
            layer._attend = MethodType(attend, layer)
        elif mode == "shuffled_condition":
            if donor is None:
                raise ValueError("Shuffled condition needs a different same-task donor")
            def replace(module, inputs):
                if inputs[0].shape != donor.shape:
                    raise ValueError("Donor condition shape mismatch")
                return (donor.to(device=inputs[0].device, dtype=inputs[0].dtype),)
            handle = layer.condition_qk.register_forward_pre_hook(replace)
        yield
    finally:
        if handle is not None:
            handle.remove()
        if had_forward:
            layer.forward = old_forward
        elif "forward" in layer.__dict__:
            del layer.forward
        if had_attend:
            layer._attend = old_attend
        elif "_attend" in layer.__dict__:
            del layer._attend


def relative_norm(value, reference):
    denominator = float(reference.double().norm())
    return float(value.double().norm()) / denominator if denominator > 0 else None


def state_digest(state):
    """Include all parameters AND persistent buffers, including dtype/shape."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def capture_path(layer):
    """Capture native tensors to quantify ACTUAL residual, not gamma alone."""
    captured, handles = {}, []
    original = layer.spatial
    had_spatial = "spatial" in layer.__dict__

    def spatial(self, q, k, v, x, context=None):
        value = original(q, k, v, x, context)
        _, _, h, w = x.shape
        qc, kc, vc = [rearrange(t, "b (head c) h w -> b head c (h w)",
                               head=self.num_heads) for t in (q, k, v)]
        weights = ((F.normalize(qc, dim=-1) @ F.normalize(kc, dim=-1).transpose(-2, -1))
                   * self.temperature).softmax(-1)
        channel = rearrange(weights @ vc, "b head c (h w) -> b (head c) h w", h=h, w=w)
        delta = self.gamma.tanh() * (value - channel)
        projected_channel = self.project_out(channel)
        # Difference cancels an output bias if a future compatible model has one.
        projected_delta = self.project_out(channel + delta) - projected_channel
        captured["contribution"] = dict(
            gamma=float(self.gamma.detach().tanh()),
            channel_rms=float(channel.square().mean().sqrt()),
            spatial_rms=float(value.square().mean().sqrt()),
            spatial_minus_channel_relative_l2=relative_norm(value - channel, channel),
            actual_residual_rms=float(delta.square().mean().sqrt()),
            actual_residual_relative_l2=relative_norm(delta, channel),
            projected_residual_rms=float(projected_delta.square().mean().sqrt()),
            projected_residual_relative_l2=relative_norm(projected_delta, projected_channel))
        return value

    def condition(module, inputs):
        captured["condition"] = inputs[0].detach().cpu().clone()

    try:
        layer.spatial = MethodType(spatial, layer)
        handles.append(layer.condition_qk.register_forward_pre_hook(condition))
        yield captured
    finally:
        for handle in handles:
            handle.remove()
        if had_spatial:
            layer.spatial = original
        else:
            del layer.spatial


def bootstrap_mean(values, clusters, repeats, seed):
    """Image-weighted mean with scene-cluster bootstrap; no one-scene CI."""
    if not values:
        return dict(mean=None, ci95_low=None, ci95_high=None, clusters=0)
    grouped = defaultdict(list)
    for value, cluster in zip(values, clusters):
        grouped[str(cluster)].append(float(value))
    mean = float(np.mean(values))
    if len(grouped) < 2 or repeats < 1:
        return dict(mean=mean, ci95_low=None, ci95_high=None, clusters=len(grouped))
    arrays = list(grouped.values())
    generator = np.random.default_rng(seed)
    means = [float(np.mean([value for i in generator.integers(0, len(arrays), len(arrays))
                            for value in arrays[i]])) for _ in range(repeats)]
    lower, upper = np.quantile(means, [.025, .975])
    return dict(mean=mean, ci95_low=float(lower), ci95_high=float(upper), clusters=len(grouped))


def metric_values(prediction, clean):
    from train_experiment import batch_ssim
    if not torch.isfinite(prediction).all():
        raise RuntimeError("Nonfinite audit prediction")
    clipped = prediction.float().clamp(0, 1)
    return dict(psnr=float(-10 * (clipped - clean).square().mean().clamp_min(1e-12).log10()),
                ssim=float(batch_ssim(clipped, clean)[0]),
                raw_l1=float(F.l1_loss(prediction.float(), clean)))


def gradient_groups(layer):
    groups = defaultdict(list)
    for name, parameter in layer.named_parameters():
        if name == "gamma":
            group = "gamma"
        elif name.startswith(("qkv.", "qkv_dwconv.")):
            group = "shared_qkv"
        elif name.startswith("project_out."):
            group = "shared_output"
        elif name == "temperature":
            group = "shared_channel_temperature"
        else:
            group = "new_matching"
        groups[group].append((name, parameter))
    groups["all_target"] = list(layer.named_parameters())
    return dict(groups)


def task_gradients(model, layer, images, targets):
    """Raw mean L1 gradients; autograd.grad never populates .grad or steps."""
    if model.training:
        raise ValueError("Diagnostic forward must use eval mode")
    groups = gradient_groups(layer)
    parameters = dict(layer.named_parameters())
    if not all(p.requires_grad for p in parameters.values()):
        raise ValueError("Enable gradients for every target-layer parameter first")
    prediction = model(images)
    loss = F.l1_loss(prediction.float(), targets.float())
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite raw L1")
    grads = torch.autograd.grad(loss, tuple(parameters.values()), allow_unused=True)
    by_name = {name: (torch.zeros_like(parameter) if grad is None else grad)
               for (name, parameter), grad in zip(parameters.items(), grads)}
    if any(not torch.isfinite(value).all() for value in by_name.values()):
        raise RuntimeError("Nonfinite target-layer gradient")
    vectors = {group: torch.cat([by_name[name].detach().float().reshape(-1).cpu()
                                for name, _ in records]) for group, records in groups.items()}
    return float(loss.detach()), vectors


def cosine(left, right):
    left, right = left.double(), right.double()
    norm_left, norm_right = float(left.norm()), float(right.norm())
    if norm_left == 0 or norm_right == 0:
        return None
    return max(-1., min(1., float(left.dot(right)) / (norm_left * norm_right)))


def summaries(rows, gradients, pairs, repeats, seed):
    task_groups, pair_groups, norm_groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        task_groups[row["task"], row["mode"]].append(row)
    quality = []
    for (task, mode), records in sorted(task_groups.items()):
        estimate = bootstrap_mean([r["delta_psnr"] for r in records],
                                  [r["scene"] for r in records], repeats, seed)
        quality.append(dict(task=task, mode=mode, count=len(records),
            psnr=float(np.mean([r["psnr"] for r in records])),
            ssim=float(np.mean([r["ssim"] for r in records])),
            delta_psnr=estimate["mean"], delta_psnr_ci95_low=estimate["ci95_low"],
            delta_psnr_ci95_high=estimate["ci95_high"], scenes=estimate["clusters"],
            mean_output_change_rms=float(np.mean([r["output_change_rms"] for r in records]))))
    for row in pairs:
        pair_groups[row["group"], row["task_a"], row["task_b"]].append(row)
    correlations = []
    for (group, task_a, task_b), records in sorted(pair_groups.items()):
        valid = [r for r in records if r["cosine"] is not None]
        estimate = bootstrap_mean([r["cosine"] for r in valid],
                                  [r["round"] for r in valid], repeats, seed)
        correlations.append(dict(group=group, task_a=task_a, task_b=task_b,
            valid_rounds=len(valid), zero_norm_rounds=len(records) - len(valid),
            negative_fraction=(sum(r["cosine"] < 0 for r in valid) / len(valid) if valid else None),
            mean_cosine=estimate["mean"], cosine_ci95_low=estimate["ci95_low"],
            cosine_ci95_high=estimate["ci95_high"]))
    for row in gradients:
        norm_groups[row["group"], row["task"]].append(row)
    norms = [dict(group=group, task=task, rounds=len(records),
                  mean_l2=float(np.mean([r["gradient_l2"] for r in records])),
                  mean_rms=float(np.mean([r["gradient_rms"] for r in records])),
                  zero_rounds=sum(r["gradient_l2"] == 0 for r in records))
             for (group, task), records in sorted(norm_groups.items())]
    return dict(quality=quality, gradient_norms=norms, gradient_cosines=correlations)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--tasks", nargs="+", choices=list(TASK_NAMES.values()), default=list(TASK_NAMES.values()))
    p.add_argument("--max-per-task", type=int, default=10, help="0 = all original validation samples")
    p.add_argument("--gradient-rounds", type=int, default=5, help="0 disables gradients")
    p.add_argument("--gradient-batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261013, help="Original TRAIN/VALIDATION split and noise seed")
    p.add_argument("--sample-seed", type=int, default=20261024)
    p.add_argument("--patch-size", type=int, default=192)
    p.add_argument("--validation-fraction", type=float, default=.1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--bootstrap", type=int, default=2000)
    for name in ("data-file-dir", "denoise-dir", "derain-dir", "dehaze-dir", "gopro-dir", "enhance-dir"):
        p.add_argument("--" + name, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def build_datasets(args):
    from train_experiment import build_parser
    opts = build_parser().parse_args([])
    opts.seed, opts.validation_fraction, opts.patch_size = args.seed, args.validation_fraction, args.patch_size
    opts.de_type = args.tasks.copy()
    for key in ("data_file_dir", "denoise_dir", "derain_dir", "dehaze_dir", "gopro_dir", "enhance_dir"):
        value = getattr(args, key)
        if value is not None:
            if Path(value).resolve() != Path(getattr(opts, key)).resolve():
                raise ValueError("This audit only supports the original study's reduced-data paths")
            setattr(opts, key, str(Path(value).resolve()) + "/")
    opts.dataset_split = "validation"
    validation = AdaIRTrainDataset(copy.deepcopy(opts))
    opts.dataset_split = "train"
    training = EpochDataset(copy.deepcopy(opts))
    held_out = {(r["de_type"], validation_group_key(r)) for r in validation.sample_ids}
    training_scenes = {(r["de_type"], validation_group_key(r)) for r in training.sample_ids}
    if held_out & training_scenes:
        raise RuntimeError("Gradient training scenes overlap validation")
    return validation, training, opts


def sample_record(dataset, index, image, clean, **extra):
    sample = dataset.sample_ids[index]
    return dict(index=index, task=TASK_NAMES[sample["de_type"]], input=str(sample["clean_id"]),
                scene=validation_group_key(sample),
                tensor_sha256=hashlib.sha256(image.numpy().tobytes() + clean.numpy().tobytes()).hexdigest(),
                **extra)


def gradient_plan(dataset, tasks, rounds, batch_size, seed):
    """Disjoint image selections across rounds where available; same 7 tasks."""
    selected = select_indices(dataset.sample_ids, tasks, 0, seed)
    by_task = {task: [i for i in selected if dataset.sample_ids[i]["de_type"] == task] for task in tasks}
    if any(len(indices) < rounds * batch_size for indices in by_task.values()):
        raise ValueError("Insufficient distinct training images for the requested gradient rounds/batch")
    result = []
    for round_id in range(rounds):
        for task in tasks:
            indices = by_task[task][round_id * batch_size:(round_id + 1) * batch_size]
            # EpochDataset controls crop/augmentation/noise using this full key.
            keys = [(i, (round_id * 7 + task) * batch_size + j, 0) for j, i in enumerate(indices)]
            result.append(dict(round=round_id, task=TASK_NAMES[task], keys=keys))
    return result


def _run(args):
    if (args.patch_size < 32 or args.patch_size % 16 or args.max_per_task < 0
            or args.gradient_rounds < 0 or args.gradient_batch_size < 1
            or args.threads < 1 or args.bootstrap < 0
            or not 0 < args.validation_fraction < 1
            or len(set(args.tasks)) != len(args.tasks)):
        raise ValueError("Invalid audit settings")
    if args.seed != 20261013 or args.patch_size != 192 or args.validation_fraction != .1:
        raise ValueError("This audit pins the original study protocol: seed=20261013, patch=192, holdout=.1")
    if args.output.exists():
        raise FileExistsError("Choose a fresh directory; existing audit results are never overwritten")
    if args.dry_run:
        print(vars(args))
        return
    if args.device == "cuda":
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    checkpoint_sha256 = file_digest(args.ckpt)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    state = {key.removeprefix("net."): value for key, value in checkpoint["state_dict"].items()}
    arm = ARMS[int(state["_context_spatial_arm"])]
    if arm not in {"local", "context"}:
        raise ValueError("Spatial contribution audit accepts only trained local/context arms")
    recorded_source = checkpoint.get("hyper_parameters", {}).get("source_sha256")
    current_source = source_digest()
    if recorded_source != current_source:
        raise RuntimeError("Model/training source fingerprint differs from this checkpoint")
    current_data = training_data_digest()
    if checkpoint.get("hyper_parameters", {}).get("training_data_sha256") != current_data:
        raise RuntimeError("Reduced training data/list fingerprint differs from this checkpoint")
    model = AdaIR(configuration="context_spatial_" + arm).float().eval().requires_grad_(False)
    model.load_state_dict(state, strict=True)
    initial_state_sha256 = state_digest(model.state_dict())
    model.to(args.device)
    layer = model.get_submodule(TARGET)
    checkpoint_metadata = dict(epoch_completed=int(checkpoint["epoch"]) + 1,
        global_step=int(checkpoint["global_step"]),
        actual_updates=checkpoint.get("context_spatial_optimizer_steps"),
        study_fingerprint=checkpoint.get("hyper_parameters", {}).get("study_fingerprint"))
    del checkpoint, state
    validation, training, data_args = build_datasets(args)
    reverse = {name: task for task, name in TASK_NAMES.items()}
    tasks = [reverse[t] for t in args.tasks]
    indices = select_indices(validation.sample_ids, tasks, args.max_per_task, args.sample_seed)
    samples, records = {}, []
    for index in indices:
        _, image, clean = validation[index]
        samples[index] = (image, clean)
        records.append(sample_record(validation, index, image, clean))
    donors = shuffle_donors(records)
    plan = gradient_plan(training, tasks, args.gradient_rounds, args.gradient_batch_size, args.sample_seed)
    gradient_samples = []
    for item in plan:
        for key in item["keys"]:
            _, image, clean = training[key]
            gradient_samples.append(sample_record(training, key[0], image, clean,
                round=item["round"], epoch_dataset_key=list(key)))
    settings = dict(version=1, checkpoint=str(args.ckpt.resolve()), checkpoint_sha256=checkpoint_sha256,
        parameter_buffer_sha256_before=initial_state_sha256,
        checkpoint_metadata=checkpoint_metadata, arm=arm, target=TARGET,
        source_sha256=current_source, audit_sha256=file_digest(__file__),
        training_data_sha256=current_data,
        original_protocol_checked=dict(seed=20261013, patch_size=192, validation_fraction=.1),
        no_optimizer=True, no_parameter_updates=True, precision="FP32_no_TF32",
        seed=args.seed, sample_seed=args.sample_seed, patch_size=args.patch_size,
        validation_fraction=args.validation_fraction, max_per_task=args.max_per_task,
        gradient_rounds=args.gradient_rounds, gradient_batch_size=args.gradient_batch_size,
        tasks=args.tasks, bootstrap=args.bootstrap, device=args.device,
        data_paths={k: getattr(data_args, k) for k in
                    ("data_file_dir", "denoise_dir", "derain_dir", "dehaze_dir", "gopro_dir", "enhance_dir")},
        validation_samples=records, shuffle_donors=donors, gradient_samples=gradient_samples,
        gradient_parameter_groups={group: [name for name, _ in members]
                                   for group, members in gradient_groups(layer).items()},
        interpretation=["Checkpoint-selection holdout crops: exploratory, not independent/full-image test",
            "Ablation delta is INTERVENTION minus NATIVE; negative means the native path helped",
            "No-condition zeros only the conditional matching logit; shared QKV/spatial relation remains",
            "Shuffling swaps normalized condition features between different images of the SAME task",
            "Gradient diagnostics use separate training scenes, mean raw L1, no clipping/autocast/updates",
            "Gradient norms are group-dependent; all_target can be dominated by the one-dimensional gamma",
            "Repeated negative cosine is local first-order conflict, not proof of benefit from PCGrad",
            "Gradient bootstrap resamples rounds; different rounds can share a training scene, so CIs are exploratory",
            "Small exploratory sample; cluster bootstrap uncorrected for multiple comparisons"])
    args.output.mkdir(parents=True)
    atomic_json(args.output / "settings.json", settings)
    rows, path_rows, grad_rows, pair_rows = [], [], [], []
    cached, native_outputs, baselines = {}, {}, {}
    started = time.monotonic()

    def save(phase):
        for name, content in (("per_image.csv", rows), ("path_contributions.csv", path_rows),
                              ("gradient_norms.csv", grad_rows), ("gradient_cosines.csv", pair_rows)):
            write_csv(args.output / name, content)
        # Update means incrementally; compute bootstrap CIs once, after the
        # fixed manifest is complete, not thousands of times during inference.
        report = summaries(rows, grad_rows, pair_rows,
                           args.bootstrap if phase == "complete" else 0, args.sample_seed)
        atomic_json(args.output / "summary.json", report)
        for name in ("quality", "gradient_norms", "gradient_cosines"):
            write_csv(args.output / f"{name}_summary.csv", report[name])
        atomic_json(args.output / "progress.json", dict(phase=phase, images=len(indices),
            native_completed=len(baselines), intervention_rows=len(rows), gradient_rows=len(grad_rows),
            elapsed_seconds=time.monotonic() - started, status="complete" if phase == "complete" else "running"))

    with torch.inference_mode():
        for position, record in enumerate(records):
            index = record["index"]
            x, y = [value[None].to(args.device) for value in samples[index]]
            with capture_path(layer) as observed:
                prediction = model(x).float()
            cached[index], native_outputs[index] = observed["condition"], prediction.cpu()
            baselines[index] = metric_values(prediction, y)
            prefix = {k: record[k] for k in ("index", "task", "scene")}
            path_rows.append(dict(**prefix, **observed["contribution"]))
            rows.append(dict(**prefix, mode="native", donor_index=None, **baselines[index],
                             delta_psnr=0., delta_ssim=0., output_change_rms=0.))
            save("native")
            print(f"native {position + 1}/{len(records)} {record['task']}", flush=True)
        for position, record in enumerate(records):
            index = record["index"]
            x, y = [value[None].to(args.device) for value in samples[index]]
            prefix = {k: record[k] for k in ("index", "task", "scene")}
            for mode in MODES[1:]:
                donor = donors[index] if mode == "shuffled_condition" else None
                if mode == "shuffled_condition" and donor is None:
                    continue
                with intervention(layer, mode, cached[donor] if donor is not None else None):
                    prediction = model(x).float()
                values = metric_values(prediction, y)
                rows.append(dict(**prefix, mode=mode, donor_index=donor, **values,
                    delta_psnr=values["psnr"] - baselines[index]["psnr"],
                    delta_ssim=values["ssim"] - baselines[index]["ssim"],
                    output_change_rms=float((prediction.cpu() - native_outputs[index]).square().mean().sqrt())))
            save("interventions")
            print(f"interventions {position + 1}/{len(records)} {record['task']}", flush=True)
    del cached, native_outputs
    layer.requires_grad_(True)
    vectors_by_round = defaultdict(dict)
    for item in plan:
        batch = [training[tuple(key)] for key in item["keys"]]
        images = torch.stack([sample[1] for sample in batch]).to(args.device)
        targets = torch.stack([sample[2] for sample in batch]).to(args.device)
        loss, vectors = task_gradients(model, layer, images, targets)
        vectors_by_round[item["round"]][item["task"]] = vectors
        for group, vector in vectors.items():
            norm = float(vector.double().norm())
            grad_rows.append(dict(round=item["round"], task=item["task"], group=group,
                raw_l1=loss, num_parameters=vector.numel(), gradient_l2=norm,
                gradient_rms=norm / vector.numel()**.5,
                image_indices="|".join(str(key[0]) for key in item["keys"])))
        round_vectors = vectors_by_round[item["round"]]
        if len(round_vectors) == len(args.tasks):
            for task_a, task_b in itertools.combinations(args.tasks, 2):
                for group in vectors:
                    pair_rows.append(dict(round=item["round"], task_a=task_a, task_b=task_b,
                        group=group, cosine=cosine(round_vectors[task_a][group], round_vectors[task_b][group])))
            del vectors_by_round[item["round"]]
        save("gradients")
        print(f"gradients round {item['round'] + 1}/{args.gradient_rounds} {item['task']} L1={loss:.6f}", flush=True)
    layer.requires_grad_(False)
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Unexpected accumulated .grad in no-update diagnostic")
    if state_digest(model.state_dict()) != initial_state_sha256:
        raise RuntimeError("Diagnostic unexpectedly changed a parameter or persistent buffer")
    if file_digest(args.ckpt) != checkpoint_sha256:
        raise RuntimeError("Checkpoint file changed while the diagnostic was running")
    atomic_json(args.output / "immutability.json", dict(parameters_and_buffers_unchanged=True,
        checkpoint_file_unchanged=True, accumulated_gradients=False))
    save("complete")


def run(args):
    """Mark failures only in a directory created by THIS invocation."""
    existed_before = args.output.exists()
    try:
        _run(args)
    except BaseException as error:
        if not existed_before and (args.output / "settings.json").is_file():
            progress_path = args.output / "progress.json"
            try:
                progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
                progress.update(status="failed", error_type=type(error).__name__, error=str(error))
                atomic_json(progress_path, progress)
            except Exception:
                pass  # Never replace the original failure with a logging error.
        raise


if __name__ == "__main__":
    run(parser().parse_args())
