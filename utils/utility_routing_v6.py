"""Task-constrained counterfactual objectives for CRUR-v6."""

from __future__ import annotations

import torch
import torch.nn.functional as F


TASK_TO_EXPERT = (1, 1, 1, 2, 3, 4, 5)
TASK_NAMES = (
    "denoise_15",
    "denoise_25",
    "denoise_50",
    "derain",
    "dehaze",
    "deblur",
    "enhance",
)
EXPERT_NAMES = ("identity", "denoise", "derain", "dehaze", "deblur", "enhance")
GLOBAL_EXPERT_NAMES = EXPERT_NAMES[1:]


def _zero(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.sum() * 0.0


def _box_blur(image: torch.Tensor, kernel_size: int) -> torch.Tensor:
    padding = kernel_size // 2
    return F.avg_pool2d(
        F.pad(image, (padding, padding, padding, padding), mode="replicate"),
        kernel_size,
        stride=1,
    )


def _gradients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        image[..., :, 1:] - image[..., :, :-1],
        image[..., 1:, :] - image[..., :-1, :],
    )


def _gradient_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction_x, prediction_y = _gradients(prediction)
    target_x, target_y = _gradients(target)
    return F.l1_loss(prediction_x, target_x) + F.l1_loss(prediction_y, target_y)


def _fft_amplitude_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # CUDA half-precision FFT only supports power-of-two dimensions.  Explicit
    # fp32 keeps arbitrary 192px training patches valid under mixed precision.
    prediction_spectrum = torch.fft.rfft2(prediction.float(), norm="ortho")
    target_spectrum = torch.fft.rfft2(target.float(), norm="ortho")
    return F.l1_loss(
        torch.log1p(prediction_spectrum.abs()),
        torch.log1p(target_spectrum.abs()),
    )


def global_degradation_routing_loss(
    global_probabilities: torch.Tensor,
    task_ids: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Supervise the image-level family prior with training-only task IDs."""

    if global_probabilities.shape != (task_ids.shape[0], len(GLOBAL_EXPERT_NAMES)):
        raise ValueError("global route probabilities must be Bx5")
    mapping = torch.tensor(TASK_TO_EXPERT, device=task_ids.device)
    targets = mapping[task_ids] - 1
    loss = F.nll_loss(global_probabilities.clamp_min(1e-8).log(), targets)
    predicted = global_probabilities.argmax(dim=1)
    return {
        "loss": loss,
        "accuracy": (predicted == targets).float().mean().detach(),
        "load": global_probabilities.mean(dim=0).detach(),
        "target_load": F.one_hot(
            targets, num_classes=len(GLOBAL_EXPERT_NAMES)
        ).float().mean(dim=0).detach(),
    }


def family_masked_utility_losses(
    candidate_restorations: torch.Tensor,
    target: torch.Tensor,
    global_probabilities: torch.Tensor,
    local_gate_probabilities: torch.Tensor,
    task_ids: torch.Tensor,
    *,
    window_size: int,
    minimum_gain: float,
    confidence_scale: float,
    focal_gamma: float = 2.0,
    positive_alpha: float = 0.75,
) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    """Learn independent identity-vs-matching-expert utility decisions.

    An unrelated expert can never become the target for a training sample.
    Clean targets are used only to construct counterfactual gate labels; task
    IDs and clean images are not required during inference.
    """

    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if minimum_gain < 0 or confidence_scale <= 0:
        raise ValueError("gain settings must be non-negative with positive scale")
    if focal_gamma < 0 or not 0 < positive_alpha < 1:
        raise ValueError("invalid focal loss settings")

    batch, experts, _, height, width = candidate_restorations.shape
    if experts != len(EXPERT_NAMES):
        raise ValueError("CRUR-v6 expects identity plus five candidates")
    if local_gate_probabilities.shape != (batch, experts - 1, height, width):
        raise ValueError("local gate probabilities must be Bx5xHxW")
    if global_probabilities.shape != (batch, experts - 1):
        raise ValueError("global probabilities must be Bx5")
    if task_ids.shape != (batch,):
        raise ValueError("task_ids must contain one task per sample")

    pixel_errors = (candidate_restorations - target.unsqueeze(1)).abs().mean(dim=2)
    padding = window_size // 2
    local_errors = F.avg_pool2d(
        F.pad(
            pixel_errors.reshape(batch * experts, 1, height, width),
            (padding, padding, padding, padding),
            mode="replicate",
        ),
        window_size,
        stride=1,
    ).reshape(batch, experts, height, width)

    mapping = torch.tensor(TASK_TO_EXPERT, device=task_ids.device)
    matching_expert = mapping[task_ids]
    matching_gate_index = matching_expert - 1
    gather_spatial = matching_expert.view(batch, 1, 1, 1).expand(
        -1, 1, height, width
    )
    gate_spatial = matching_gate_index.view(batch, 1, 1, 1).expand(
        -1, 1, height, width
    )

    detached_errors = local_errors.detach()
    base_error = detached_errors[:, 0]
    family_error = detached_errors.gather(1, gather_spatial).squeeze(1)
    family_pixel_error = pixel_errors.gather(1, gather_spatial).squeeze(1)
    matching_gate = local_gate_probabilities.gather(1, gate_spatial).squeeze(1)

    gain = base_error - family_error
    useful = gain > minimum_gain
    signal = (gain - minimum_gain).abs()
    confidence = signal / (signal + confidence_scale)
    confidence_sum = confidence.sum().clamp_min(1.0)

    target_gate = useful.to(matching_gate.dtype)
    selected_probability = torch.where(
        useful, matching_gate, 1.0 - matching_gate
    ).clamp_min(1e-8)
    alpha = torch.where(
        useful,
        torch.full_like(matching_gate, positive_alpha),
        torch.full_like(matching_gate, 1.0 - positive_alpha),
    )
    focal = (1.0 - selected_probability).pow(focal_gamma)
    route_loss = -(
        confidence * alpha * focal * selected_probability.log()
    ).sum() / (confidence * alpha).sum().clamp_min(1.0)

    useful_weight = confidence * target_gate
    expert_loss = (
        useful_weight * family_pixel_error
    ).sum() / useful_weight.sum().clamp_min(1.0)

    predicted_useful = matching_gate >= 0.5
    accuracy = (
        confidence * (predicted_useful == useful).to(confidence.dtype)
    ).sum() / confidence_sum

    effective_expert_weights = (
        global_probabilities.unsqueeze(-1).unsqueeze(-1)
        * local_gate_probabilities
    )
    identity_weight = 1.0 - effective_expert_weights.sum(dim=1, keepdim=True)
    route_probabilities = torch.cat(
        (identity_weight.clamp_min(0.0), effective_expert_weights), dim=1
    )
    route_load = route_probabilities.mean(dim=(0, 2, 3))

    oracle_indices = torch.where(
        useful, matching_expert.view(batch, 1, 1), torch.zeros_like(matching_gate_index).view(batch, 1, 1)
    )
    hard_oracle = F.one_hot(oracle_indices, num_classes=experts).permute(0, 3, 1, 2)
    oracle_load = hard_oracle.float().mean(dim=(0, 2, 3))
    balance_loss = experts * (route_load - oracle_load.detach()).square().mean()

    selected_pixel_error = torch.where(
        useful, family_pixel_error, pixel_errors[:, 0]
    )
    gate_entropy = -(
        matching_gate * matching_gate.clamp_min(1e-8).log()
        + (1.0 - matching_gate)
        * (1.0 - matching_gate).clamp_min(1e-8).log()
    ).mean()

    task_delta_psnr: dict[str, torch.Tensor] = {}
    task_useful_fraction: dict[str, torch.Tensor] = {}
    task_gate_accuracy: dict[str, torch.Tensor] = {}
    task_oracle_gain: dict[str, torch.Tensor] = {}
    task_gate_load: dict[str, torch.Tensor] = {}
    for task_id, task_name in enumerate(TASK_NAMES):
        mask = task_ids == task_id
        if not mask.any():
            continue
        base_mse = (
            candidate_restorations[mask, 0] - target[mask]
        ).float().square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        expert_index = TASK_TO_EXPERT[task_id]
        expert_mse = (
            candidate_restorations[mask, expert_index] - target[mask]
        ).float().square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        task_delta_psnr[task_name] = (
            10.0 * torch.log10(base_mse / expert_mse)
        ).mean().detach()
        task_useful_fraction[task_name] = useful[mask].float().mean().detach()
        task_oracle_gain[task_name] = torch.where(
            useful[mask], gain[mask], torch.zeros_like(gain[mask])
        ).mean().detach()
        task_gate_load[task_name] = matching_gate[mask].mean().detach()
        task_confidence = confidence[mask]
        task_gate_accuracy[task_name] = (
            task_confidence
            * (predicted_useful[mask] == useful[mask]).to(task_confidence.dtype)
        ).sum().div(task_confidence.sum().clamp_min(1.0)).detach()

    return {
        "route": route_loss,
        "expert": expert_loss,
        "balance": balance_loss,
        "accuracy": accuracy.detach(),
        "route_entropy": gate_entropy.detach(),
        "oracle_entropy": torch.zeros((), device=target.device),
        "oracle_l1": selected_pixel_error.mean().detach(),
        "oracle_gain": torch.where(useful, gain, torch.zeros_like(gain)).mean().detach(),
        "confidence": confidence.mean().detach(),
        "useful_fraction": useful.float().mean().detach(),
        "route_load": route_load.detach(),
        "oracle_load": oracle_load.detach(),
        "task_delta_psnr": task_delta_psnr,
        "task_useful_fraction": task_useful_fraction,
        "task_gate_accuracy": task_gate_accuracy,
        "task_oracle_gain": task_oracle_gain,
        "task_gate_load": task_gate_load,
    }


def task_specialized_residual_losses(
    candidate_restorations: torch.Tensor,
    base_restored: torch.Tensor,
    degraded: torch.Tensor,
    target: torch.Tensor,
    task_ids: torch.Tensor,
    *,
    weak_expert_boost: float = 2.0,
    rain_mask_threshold: float = 5.0 / 255.0,
    rain_mask_dilation: int = 5,
) -> dict[str, torch.Tensor]:
    """Train task experts on target residuals with degradation-aware losses."""

    if candidate_restorations.shape[1] != len(EXPERT_NAMES):
        raise ValueError("CRUR-v6 expects identity plus five candidates")
    if weak_expert_boost <= 0:
        raise ValueError("weak_expert_boost must be positive")
    mapping = torch.tensor(TASK_TO_EXPERT, device=task_ids.device)
    target_experts = mapping[task_ids]
    desired_residual = (target - base_restored).detach()
    losses: dict[str, torch.Tensor] = {}

    for expert_index, name in enumerate(EXPERT_NAMES[1:], start=1):
        mask = target_experts == expert_index
        candidate = candidate_restorations[:, expert_index]
        if not mask.any():
            losses[name] = _zero(candidate)
            continue
        prediction = candidate[mask]
        reference = target[mask]
        correction = prediction - base_restored[mask]
        residual_reference = desired_residual[mask]
        loss = F.l1_loss(correction, residual_reference)

        if name == "denoise":
            prediction_high = prediction - _box_blur(prediction, 7)
            reference_high = reference - _box_blur(reference, 7)
            loss = (
                loss
                + 0.30 * F.l1_loss(prediction_high, reference_high)
                + 0.10 * _gradient_loss(prediction, reference)
            )
        elif name == "derain":
            rain_mask = (
                (degraded[mask] - reference).abs().amax(dim=1, keepdim=True)
                > rain_mask_threshold
            ).to(prediction.dtype)
            if rain_mask_dilation > 1:
                rain_mask = F.max_pool2d(
                    rain_mask,
                    rain_mask_dilation,
                    stride=1,
                    padding=rain_mask_dilation // 2,
                )
            residual_error = (correction - residual_reference).abs() * rain_mask
            denominator = rain_mask.sum() * prediction.shape[1]
            region_loss = residual_error.sum() / denominator.clamp_min(1.0)
            loss = loss + region_loss + 0.20 * _gradient_loss(prediction, reference)
        elif name == "dehaze":
            loss = loss + 0.30 * F.l1_loss(
                _box_blur(prediction, 15), _box_blur(reference, 15)
            )
            loss = loss + 0.10 * F.l1_loss(
                prediction.mean(dim=(-2, -1)), reference.mean(dim=(-2, -1))
            )
        elif name == "deblur":
            loss = (
                loss
                + 0.20 * _gradient_loss(prediction, reference)
                + 0.10 * _fft_amplitude_loss(prediction, reference)
            )
        elif name == "enhance":
            loss = loss + 0.35 * F.l1_loss(
                _box_blur(prediction, 15), _box_blur(reference, 15)
            )
            loss = loss + 0.15 * F.l1_loss(
                prediction.mean(dim=(-2, -1)), reference.mean(dim=(-2, -1))
            )
        losses[name] = loss

    active_losses = []
    for expert_index, name in enumerate(EXPERT_NAMES[1:], start=1):
        if (target_experts == expert_index).any():
            weight = weak_expert_boost if name in {"denoise", "derain", "deblur"} else 1.0
            active_losses.append((losses[name], weight))
    total_weight = sum(weight for _, weight in active_losses)
    specialist = sum(loss * weight for loss, weight in active_losses) / max(
        total_weight, 1.0
    )

    corrections = candidate_restorations[:, 1:] - base_restored.unsqueeze(1)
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
