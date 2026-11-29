"""Task-specialized experts and benefit-aware counterfactual routing."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _box_blur(image: torch.Tensor, kernel_size: int) -> torch.Tensor:
    padding = kernel_size // 2
    image = F.pad(image, (padding, padding, 0, 0), mode="replicate")
    image = F.avg_pool2d(image, kernel_size=(1, kernel_size), stride=1)
    image = F.pad(image, (0, 0, padding, padding), mode="replicate")
    return F.avg_pool2d(image, kernel_size=(kernel_size, 1), stride=1)


def _gradients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        image[..., :, 1:] - image[..., :, :-1],
        image[..., 1:, :] - image[..., :-1, :],
    )


def _zero(candidate: torch.Tensor) -> torch.Tensor:
    return candidate.sum() * 0.0


def task_specialist_losses(
    candidate_restorations: torch.Tensor,
    target: torch.Tensor,
    task_ids: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Use training task IDs only to bootstrap heterogeneous expert skills.

    The router remains degradation-label free. Each expert receives direct
    reconstruction supervision on the task families matching its inductive
    bias, preventing all candidates from converging to the same weak update.
    """

    if candidate_restorations.shape[1] != 4:
        raise ValueError("CRUR-v3 expects identity plus three trainable experts")
    if task_ids.shape != (candidate_restorations.shape[0],):
        raise ValueError("task_ids must contain one ID per batch item")

    base = candidate_restorations[:, 0]
    detail = candidate_restorations[:, 1]
    directional = candidate_restorations[:, 2]
    photometric = candidate_restorations[:, 3]

    detail_mask = task_ids < 3
    directional_mask = (task_ids == 3) | (task_ids == 5)
    photometric_mask = (task_ids == 4) | (task_ids == 6)

    if detail_mask.any():
        prediction = detail[detail_mask]
        reference = target[detail_mask]
        prediction_low = _box_blur(prediction, 7)
        reference_low = _box_blur(reference, 7)
        detail_loss = F.l1_loss(prediction, reference)
        detail_loss = detail_loss + 0.25 * F.l1_loss(
            prediction - prediction_low,
            reference - reference_low,
        )
        detail_loss = detail_loss + 0.01 * (
            prediction - base[detail_mask]
        ).abs().mean()
    else:
        detail_loss = _zero(detail)

    if directional_mask.any():
        prediction = directional[directional_mask]
        reference = target[directional_mask]
        prediction_x, prediction_y = _gradients(prediction)
        reference_x, reference_y = _gradients(reference)
        directional_loss = F.l1_loss(prediction, reference)
        directional_loss = directional_loss + 0.25 * (
            F.l1_loss(prediction_x, reference_x)
            + F.l1_loss(prediction_y, reference_y)
        )
        directional_loss = directional_loss + 0.01 * _box_blur(
            prediction - base[directional_mask], 15
        ).abs().mean()
    else:
        directional_loss = _zero(directional)

    if photometric_mask.any():
        prediction = photometric[photometric_mask]
        reference = target[photometric_mask]
        prediction_low = _box_blur(prediction, 15)
        reference_low = _box_blur(reference, 15)
        color_loss = F.l1_loss(
            prediction.mean(dim=(-2, -1)),
            reference.mean(dim=(-2, -1)),
        )
        photometric_loss = F.l1_loss(prediction, reference)
        photometric_loss = (
            photometric_loss
            + 0.25 * F.l1_loss(prediction_low, reference_low)
            + 0.10 * color_loss
        )
        high_leakage = (
            prediction
            - base[photometric_mask]
            - _box_blur(prediction - base[photometric_mask], 15)
        ).abs().mean()
        photometric_loss = photometric_loss + 0.01 * high_leakage
    else:
        photometric_loss = _zero(photometric)

    active = max(
        int(detail_mask.any())
        + int(directional_mask.any())
        + int(photometric_mask.any()),
        1,
    )
    specialist = (
        detail_loss + directional_loss + photometric_loss
    ) / active

    corrections = candidate_restorations[:, 1:] - base.unsqueeze(1)
    flattened = corrections.flatten(start_dim=2)
    normalized = F.normalize(flattened, dim=-1, eps=1e-6)
    similarity = normalized @ normalized.transpose(1, 2)
    off_diagonal = ~torch.eye(
        3, dtype=torch.bool, device=similarity.device
    ).unsqueeze(0)
    diversity = similarity.masked_select(off_diagonal).square().mean()

    return {
        "specialist": specialist,
        "detail": detail_loss,
        "directional": directional_loss,
        "photometric": photometric_loss,
        "diversity": diversity,
    }


def benefit_aware_utility_losses(
    candidate_restorations: torch.Tensor,
    target: torch.Tensor,
    route_probabilities: torch.Tensor,
    *,
    temperature: float,
    window_size: int,
    minimum_gain: float,
    confidence_scale: float,
) -> dict[str, torch.Tensor]:
    """Route only when an expert beats the identity path by a real margin."""

    if temperature <= 0 or confidence_scale <= 0:
        raise ValueError("temperature and confidence_scale must be positive")
    if minimum_gain < 0:
        raise ValueError("minimum_gain must be non-negative")
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")

    batch, experts, _, height, width = candidate_restorations.shape
    if experts < 2:
        raise ValueError("benefit-aware routing needs identity and an expert")
    if route_probabilities.shape != (batch, experts, height, width):
        raise ValueError("route probabilities and candidate shapes do not match")

    pixel_errors = (
        candidate_restorations - target.unsqueeze(1)
    ).abs().mean(dim=2)
    padding = window_size // 2
    local_errors = F.avg_pool2d(
        F.pad(
            pixel_errors.reshape(batch * experts, 1, height, width),
            (padding, padding, padding, padding),
            mode="replicate",
        ),
        kernel_size=window_size,
        stride=1,
    ).reshape(batch, experts, height, width)

    detached = local_errors.detach()
    base_error = detached[:, 0]
    non_identity_errors, non_identity_indices = detached[:, 1:].sort(dim=1)
    best_error = non_identity_errors[:, 0]
    best_expert = non_identity_indices[:, 0] + 1
    gain = base_error - best_error
    useful = gain > minimum_gain
    winner = torch.where(useful, best_expert, torch.zeros_like(best_expert))

    if experts > 2:
        expert_separation = non_identity_errors[:, 1] - best_error
    else:
        expert_separation = gain.abs()
    useful_signal = torch.minimum(
        (gain - minimum_gain).clamp_min(0.0),
        expert_separation.clamp_min(0.0),
    )
    identity_signal = (minimum_gain - gain).clamp_min(0.0)
    signal = torch.where(useful, useful_signal, identity_signal)
    confidence = signal / (signal + confidence_scale)
    confidence_sum = confidence.sum().clamp_min(1.0)

    selected_probability = route_probabilities.gather(
        1, winner.unsqueeze(1)
    ).squeeze(1)
    route_loss = -(
        confidence * selected_probability.clamp_min(1e-8).log()
    ).sum() / confidence_sum

    selected_pixel_error = pixel_errors.gather(
        1, winner.unsqueeze(1)
    ).squeeze(1)
    trainable_weight = confidence * useful.to(confidence.dtype)
    expert_loss = (
        trainable_weight * selected_pixel_error
    ).sum() / trainable_weight.sum().clamp_min(1.0)

    hard_oracle = F.one_hot(winner, num_classes=experts).permute(0, 3, 1, 2)
    hard_oracle = hard_oracle.to(route_probabilities.dtype)
    route_load = route_probabilities.mean(dim=(0, 2, 3))
    oracle_load = (
        hard_oracle * confidence.unsqueeze(1)
    ).sum(dim=(0, 2, 3)) / confidence_sum
    balance_loss = experts * (
        route_load - oracle_load.detach()
    ).square().mean()

    predicted = route_probabilities.argmax(dim=1)
    accuracy = (
        confidence * (predicted == winner).to(confidence.dtype)
    ).sum() / confidence_sum
    route_entropy = -(
        route_probabilities * route_probabilities.clamp_min(1e-8).log()
    ).sum(dim=1).mean()
    soft_oracle = torch.softmax(-detached / temperature, dim=1)
    oracle_entropy = -(
        soft_oracle * soft_oracle.clamp_min(1e-8).log()
    ).sum(dim=1).mean()

    return {
        "route": route_loss,
        "expert": expert_loss,
        "balance": balance_loss,
        "accuracy": accuracy.detach(),
        "route_entropy": route_entropy.detach(),
        "oracle_entropy": oracle_entropy.detach(),
        "oracle_l1": selected_pixel_error.mean().detach(),
        "oracle_gain": torch.where(
            useful, gain, torch.zeros_like(gain)
        ).mean().detach(),
        "confidence": confidence.mean().detach(),
        "useful_fraction": useful.float().mean().detach(),
        "route_load": route_load.detach(),
        "oracle_load": oracle_load.detach(),
    }
