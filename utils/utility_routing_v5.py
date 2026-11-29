"""Task-separated experts and hierarchical routing losses for CRUR-v5."""

from __future__ import annotations

import torch
import torch.nn.functional as F


TASK_TO_EXPERT = (1, 1, 1, 2, 3, 4, 5)
EXPERT_NAMES = ("identity", "denoise", "derain", "dehaze", "deblur", "enhance")
GLOBAL_EXPERT_NAMES = EXPERT_NAMES[1:]


def _box_blur(image: torch.Tensor, kernel_size: int) -> torch.Tensor:
    padding = kernel_size // 2
    return F.avg_pool2d(
        F.pad(image, (padding, padding, padding, padding), mode="replicate"),
        kernel_size,
        stride=1,
    )


def _gradient_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction_x = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_x = target[..., :, 1:] - target[..., :, :-1]
    prediction_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    return F.l1_loss(prediction_x, target_x) + F.l1_loss(prediction_y, target_y)


def _zero(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.sum() * 0.0


def task_separated_specialist_losses(
    candidate_restorations: torch.Tensor,
    degraded: torch.Tensor,
    target: torch.Tensor,
    task_ids: torch.Tensor,
    *,
    weak_expert_boost: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Train one expert per restoration family and suppress off-task leakage."""

    if candidate_restorations.shape[1] != len(EXPERT_NAMES):
        raise ValueError("CRUR-v5 expects identity plus five task experts")
    if task_ids.shape != (candidate_restorations.shape[0],):
        raise ValueError("task_ids must contain one ID per batch item")
    if weak_expert_boost <= 0:
        raise ValueError("weak_expert_boost must be positive")

    mapping = torch.tensor(TASK_TO_EXPERT, device=task_ids.device)
    target_experts = mapping[task_ids]
    base = candidate_restorations[:, 0]
    losses: dict[str, torch.Tensor] = {}

    for expert_index, name in enumerate(EXPERT_NAMES[1:], start=1):
        mask = target_experts == expert_index
        candidate = candidate_restorations[:, expert_index]
        if not mask.any():
            losses[name] = _zero(candidate)
            continue

        prediction = candidate[mask]
        reference = target[mask]
        task_degraded = degraded[mask]
        loss = F.l1_loss(prediction, reference)

        if name == "denoise":
            loss = loss + 0.25 * F.l1_loss(
                prediction - _box_blur(prediction, 7),
                reference - _box_blur(reference, 7),
            )
        elif name == "derain":
            rain_mask = (
                (task_degraded - reference).abs().amax(dim=1, keepdim=True)
                > 5.0 / 255.0
            ).to(prediction.dtype)
            rain_mask = F.max_pool2d(rain_mask, 5, stride=1, padding=2)
            region_error = (prediction - reference).abs() * rain_mask
            denominator = rain_mask.sum() * prediction.shape[1]
            region_loss = region_error.sum() / denominator.clamp_min(1.0)
            loss = loss + 0.50 * region_loss + 0.20 * _gradient_loss(
                prediction, reference
            )
        elif name == "dehaze":
            loss = loss + 0.30 * F.l1_loss(
                _box_blur(prediction, 15), _box_blur(reference, 15)
            )
            loss = loss + 0.10 * F.l1_loss(
                prediction.mean(dim=(-2, -1)), reference.mean(dim=(-2, -1))
            )
        elif name == "deblur":
            loss = loss + 0.35 * _gradient_loss(prediction, reference)
            loss = loss + 0.15 * F.l1_loss(
                prediction - _box_blur(prediction, 7),
                reference - _box_blur(reference, 7),
            )
        elif name == "enhance":
            loss = loss + 0.35 * F.l1_loss(
                _box_blur(prediction, 15), _box_blur(reference, 15)
            )
            loss = loss + 0.15 * F.l1_loss(
                prediction.mean(dim=(-2, -1)), reference.mean(dim=(-2, -1))
            )
        losses[name] = loss

    active_losses = [
        (
            losses[name],
            weak_expert_boost
            if name in {"denoise", "derain", "deblur"}
            else 1.0,
        )
        for index, name in enumerate(EXPERT_NAMES[1:], start=1)
        if (target_experts == index).any()
    ]
    active_weight = sum(weight for _, weight in active_losses)
    specialist = sum(loss * weight for loss, weight in active_losses) / max(
        active_weight, 1.0
    )

    corrections = candidate_restorations[:, 1:] - base.unsqueeze(1)
    leakage_terms = []
    for expert_offset in range(corrections.shape[1]):
        off_task = target_experts != expert_offset + 1
        if off_task.any():
            leakage_terms.append(corrections[off_task, expert_offset].abs().mean())
    leakage = sum(leakage_terms) / max(len(leakage_terms), 1)

    flattened = corrections.flatten(start_dim=2)
    normalized = F.normalize(flattened, dim=-1, eps=1e-6)
    similarity = normalized @ normalized.transpose(1, 2)
    off_diagonal = ~torch.eye(
        corrections.shape[1], dtype=torch.bool, device=corrections.device
    ).unsqueeze(0)
    diversity = similarity.masked_select(off_diagonal).square().mean()

    return {
        "specialist": specialist,
        "leakage": leakage,
        "diversity": diversity,
        **losses,
    }


def global_degradation_routing_loss(
    global_probabilities: torch.Tensor,
    task_ids: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Supervise the image-level prior; no task ID is used during inference."""

    if global_probabilities.shape != (task_ids.shape[0], len(GLOBAL_EXPERT_NAMES)):
        raise ValueError("global route probabilities must be Bx5")
    mapping = torch.tensor(TASK_TO_EXPERT, device=task_ids.device)
    targets = mapping[task_ids] - 1
    loss = F.nll_loss(global_probabilities.clamp_min(1e-8).log(), targets)
    predicted = global_probabilities.argmax(dim=1)
    load = global_probabilities.mean(dim=0)
    target_load = F.one_hot(
        targets, num_classes=len(GLOBAL_EXPERT_NAMES)
    ).float().mean(dim=0)
    return {
        "loss": loss,
        "accuracy": (predicted == targets).float().mean().detach(),
        "load": load.detach(),
        "target_load": target_load.detach(),
    }
