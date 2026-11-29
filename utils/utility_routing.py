"""Training objectives for counterfactual restoration-utility routing."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def counterfactual_utility_losses(
    candidate_restorations: torch.Tensor,
    target: torch.Tensor,
    route_probabilities: torch.Tensor,
    *,
    temperature: float,
    window_size: int,
) -> dict[str, torch.Tensor]:
    """Build local oracle routes from candidate reconstruction errors.

    Args:
        candidate_restorations: Tensor shaped ``B x K x C x H x W``.
        target: Clean target tensor shaped ``B x C x H x W``.
        route_probabilities: Predicted routes shaped ``B x K x H x W``.
        temperature: Soft-oracle temperature in normalized pixel-error units.
        window_size: Odd local averaging window used to stabilize oracle labels.
    """

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if candidate_restorations.ndim != 5:
        raise ValueError("candidate_restorations must have shape B x K x C x H x W")

    batch, experts, _, height, width = candidate_restorations.shape
    if route_probabilities.shape != (batch, experts, height, width):
        raise ValueError("route probabilities and candidate shapes do not match")

    pixel_errors = (
        candidate_restorations - target.unsqueeze(1)
    ).abs().mean(dim=2)
    flat_errors = pixel_errors.reshape(batch * experts, 1, height, width)
    padding = window_size // 2
    local_errors = F.avg_pool2d(
        F.pad(
            flat_errors,
            (padding, padding, padding, padding),
            mode="replicate",
        ),
        kernel_size=window_size,
        stride=1,
        padding=0,
    ).reshape(batch, experts, height, width)

    oracle_probabilities = torch.softmax(
        -local_errors.detach() / temperature, dim=1
    )
    route_loss = -(
        oracle_probabilities
        * route_probabilities.clamp_min(1e-8).log()
    ).sum(dim=1).mean()

    # The detached oracle softly assigns each pixel to the currently most
    # useful expert, allowing heterogeneous experts to specialize jointly.
    expert_loss = (
        oracle_probabilities * pixel_errors
    ).sum(dim=1).mean()

    average_load = route_probabilities.mean(dim=(0, 2, 3))
    oracle_load = oracle_probabilities.mean(dim=(0, 2, 3))
    uniform_load = torch.full_like(average_load, 1.0 / experts)
    balance_loss = experts * (average_load - uniform_load).square().mean()

    predicted_route = route_probabilities.argmax(dim=1)
    oracle_route = oracle_probabilities.argmax(dim=1)
    route_accuracy = (predicted_route == oracle_route).float().mean()
    route_entropy = -(
        route_probabilities * route_probabilities.clamp_min(1e-8).log()
    ).sum(dim=1).mean()
    oracle_entropy = -(
        oracle_probabilities * oracle_probabilities.clamp_min(1e-8).log()
    ).sum(dim=1).mean()
    oracle_l1 = pixel_errors.min(dim=1).values.mean()

    return {
        "route": route_loss,
        "expert": expert_loss,
        "balance": balance_loss,
        "accuracy": route_accuracy,
        "route_entropy": route_entropy,
        "oracle_entropy": oracle_entropy,
        "oracle_l1": oracle_l1,
        "route_load": average_load.detach(),
        "oracle_load": oracle_load.detach(),
    }
