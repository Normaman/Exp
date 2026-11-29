"""Specialization and confidence-aware routing objectives for CRUR-v2."""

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
    horizontal = image[..., :, 1:] - image[..., :, :-1]
    vertical = image[..., 1:, :] - image[..., :-1, :]
    return horizontal, vertical


def specialist_losses(
    candidate_restorations: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Give the three trainable experts deliberately different objectives."""

    if candidate_restorations.shape[1] != 4:
        raise ValueError("CRUR-v2 expects identity plus three trainable experts")

    base = candidate_restorations[:, 0]
    detail = candidate_restorations[:, 1]
    directional = candidate_restorations[:, 2]
    photometric = candidate_restorations[:, 3]

    target_low = _box_blur(target, 15)
    detail_low = _box_blur(detail, 15)
    detail_correction_low = _box_blur(detail - base, 15)
    detail_loss = F.l1_loss(detail - detail_low, target - target_low)
    detail_loss = detail_loss + 0.1 * detail_correction_low.abs().mean()

    directional_x, directional_y = _gradients(directional)
    target_x, target_y = _gradients(target)
    directional_correction_low = _box_blur(
        directional - base, 15
    )
    directional_loss = 0.5 * (
        F.l1_loss(directional_x, target_x)
        + F.l1_loss(directional_y, target_y)
    )
    directional_loss = (
        directional_loss + 0.1 * directional_correction_low.abs().mean()
    )

    photometric_low = _box_blur(photometric, 15)
    photometric_correction = photometric - base
    photometric_correction_low = _box_blur(photometric_correction, 15)
    photometric_high_leakage = (
        photometric_correction - photometric_correction_low
    ).abs().mean()
    color_loss = F.l1_loss(
        photometric.mean(dim=(-2, -1)), target.mean(dim=(-2, -1))
    )
    photometric_loss = (
        F.l1_loss(photometric_low, target_low)
        + 0.2 * color_loss
        + 0.1 * photometric_high_leakage
    )

    # Subtracting the live base branch makes these regularizers act on expert
    # corrections; shared-backbone contributions cancel instead of being
    # pushed merely to manufacture diversity.
    corrections = candidate_restorations[:, 1:] - base.unsqueeze(1)
    flattened = corrections.flatten(start_dim=2)
    normalized = F.normalize(flattened, dim=-1, eps=1e-6)
    similarity = normalized @ normalized.transpose(1, 2)
    off_diagonal = ~torch.eye(
        3, dtype=torch.bool, device=similarity.device
    ).unsqueeze(0)
    diversity_loss = similarity.masked_select(off_diagonal).square().mean()

    specialist = (detail_loss + directional_loss + photometric_loss) / 3
    return {
        "specialist": specialist,
        "detail": detail_loss,
        "directional": directional_loss,
        "photometric": photometric_loss,
        "diversity": diversity_loss,
    }


def confidence_aware_utility_losses(
    candidate_restorations: torch.Tensor,
    target: torch.Tensor,
    route_probabilities: torch.Tensor,
    *,
    temperature: float,
    window_size: int,
) -> dict[str, torch.Tensor]:
    """Train routing from hard counterfactual winners weighted by their margin."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")

    batch, experts, _, height, width = candidate_restorations.shape
    if route_probabilities.shape != (batch, experts, height, width):
        raise ValueError("route probabilities and candidate shapes do not match")

    pixel_errors = (
        candidate_restorations - target.unsqueeze(1)
    ).abs().mean(dim=2)
    padding = window_size // 2
    flat_errors = pixel_errors.reshape(batch * experts, 1, height, width)
    local_errors = F.avg_pool2d(
        F.pad(
            flat_errors,
            (padding, padding, padding, padding),
            mode="replicate",
        ),
        kernel_size=window_size,
        stride=1,
    ).reshape(batch, experts, height, width)

    detached_errors = local_errors.detach()
    sorted_errors, sorted_indices = detached_errors.sort(dim=1)
    winner = sorted_indices[:, 0]
    margin = sorted_errors[:, 1] - sorted_errors[:, 0]
    median_margin = margin.flatten(1).median(dim=1).values.view(batch, 1, 1)
    confidence = (margin / median_margin.clamp_min(1e-6)).clamp(max=1.0)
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
    expert_loss = (
        confidence * selected_pixel_error
    ).sum() / confidence_sum

    hard_oracle = F.one_hot(winner, num_classes=experts).permute(0, 3, 1, 2)
    hard_oracle = hard_oracle.to(route_probabilities.dtype)
    route_load = route_probabilities.mean(dim=(0, 2, 3))
    oracle_load = (
        hard_oracle * confidence.unsqueeze(1)
    ).sum(dim=(0, 2, 3)) / confidence_sum
    uniform = torch.full_like(route_load, 1.0 / experts)
    balance_loss = experts * (route_load - uniform).square().mean()

    predicted = route_probabilities.argmax(dim=1)
    accuracy = (
        confidence * (predicted == winner).to(confidence.dtype)
    ).sum() / confidence_sum
    route_entropy = -(
        route_probabilities * route_probabilities.clamp_min(1e-8).log()
    ).sum(dim=1).mean()
    soft_oracle = torch.softmax(-detached_errors / temperature, dim=1)
    oracle_entropy = -(
        soft_oracle * soft_oracle.clamp_min(1e-8).log()
    ).sum(dim=1).mean()

    base_l1 = pixel_errors[:, 0].mean()
    oracle_l1 = selected_pixel_error.mean()
    return {
        "route": route_loss,
        "expert": expert_loss,
        "balance": balance_loss,
        "accuracy": accuracy.detach(),
        "route_entropy": route_entropy.detach(),
        "oracle_entropy": oracle_entropy.detach(),
        "oracle_l1": oracle_l1.detach(),
        "oracle_gain": (base_l1 - oracle_l1).detach(),
        "confidence": confidence.mean().detach(),
        "route_load": route_load.detach(),
        "oracle_load": oracle_load.detach(),
    }
