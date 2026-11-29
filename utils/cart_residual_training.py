"""Quality-supervised residual specialization; GT is training-only.

Candidate quality is end-to-end RGB MSE, not a feature-space diversity loss.
Use a detached common prefix, serial no-grad scoring and one checkpointed
gradient suffix. This avoids retaining four complete decoder autograd graphs.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def cyclic_assignments(batch_size, step, num_experts, device):
    return (torch.arange(batch_size, device=device) + step * batch_size) % num_experts


def fair_winners(errors, cyclic):
    """Lowest MSE, rotating priority ONLY for numerical ties, never always e0."""
    best = errors.min(dim=1, keepdim=True).values
    ties = torch.isclose(errors, best, atol=1e-12, rtol=1e-7)
    order = (cyclic[:, None] + torch.arange(errors.shape[1], device=errors.device)) % errors.shape[1]
    first = ties.gather(1, order).long().argmax(dim=1, keepdim=True)
    return order.gather(1, first).squeeze(1)


def quality_targets(errors, temperature=0.01, minimum_gain=1e-4):
    """Errors [B, base+experts]; abstain when no expert improves relative MSE.

    Soft targets over beneficial SINGLE-expert candidates. These are not an
    oracle for Top-2 mixtures: the routed mixture still needs its RGB loss.
    """
    if temperature <= 0 or minimum_gain < 0:
        raise ValueError("Quality temperature must be positive and minimum gain nonnegative")
    gains = (errors[:, :1] - errors) / errors[:, :1].clamp_min(1e-12)
    beneficial = gains > minimum_gain
    beneficial[:, 0] = True
    targets = (gains / temperature).masked_fill(~beneficial, -torch.inf).softmax(dim=1)
    return targets.detach()


def residual_training_loss(model, degraded, clean, *, epoch, step, warmup_epochs=3,
                           specialize_epochs=6, router_weight=0.01):
    bank = model.residual_bank
    context = model.encode_context(degraded)
    count, batch_size = len(bank.experts), degraded.shape[0]
    cyclic = cyclic_assignments(batch_size, step, count, degraded.device)
    is_specialized = bank.mode in {"specialize", "routed"}
    warmup = is_specialized and epoch < warmup_epochs
    joint = bank.mode == "routed" and epoch >= warmup_epochs + specialize_epochs
    metrics = {}
    router_loss = degraded.new_zeros((), dtype=torch.float32)
    if is_specialized and not warmup:
        with torch.no_grad():
            # No clamping during training: matching the raw L1 reconstruction
            # objective avoids rewarding out-of-range saturated predictions.
            base = model.decode_context(context, torch.zeros_like(context.low))
            base_error = (base.float() - clean.float()).square().mean((1, 2, 3))
            errors = [base_error]
            for expert in bank.experts:
                correction = bank.scale * expert(context.low, context.high)
                candidate = model.decode_context(context, correction)
                errors.append((candidate.float() - clean.float()).square().mean((1, 2, 3)))
            errors = torch.stack(errors, dim=1)
            selected = fair_winners(errors[:, 1:], cyclic)
            # Deterministic 20% cyclic exposure prevents winner-only starvation
            # without making balanced outputs an optimization objective.
            explore = (torch.arange(batch_size, device=degraded.device) + step * batch_size) % 5 == 0
            selected = torch.where(explore, cyclic, selected)
            targets = quality_targets(errors)
            metrics.update({
                "cart_residual_oracle_gain_db": (10 * (errors[:, 0].clamp_min(1e-12) /
                    errors.min(dim=1).values.clamp_min(1e-12)).log10()).mean(),
                "cart_residual_beneficial_fraction": (errors[:, 1:].min(dim=1).values < errors[:, 0]).float().mean(),
                "cart_residual_exposure_fraction": explore.float().mean(),
            })
        if bank.router is not None:
            logits = bank.logits(context.low, context.high, context.task).float()
            router_loss = -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    else:
        selected = cyclic

    if joint or bank.mode in {"single", "uniform"}:
        weights = bank.weights(context.low, context.high, context.task)
    else:
        # Warmup/specialization exposes one expert; no GT-selected route is
        # ever used by model.forward(), validation or test.
        weights = F.one_hot(selected, count).to(context.low.dtype)
        if bank.router is not None:
            weights = F.pad(weights, (1, 0))  # keep class 0=bypass in ALL stages
        bank.latest_weights = weights.detach()
    correction = bank.correction(context.low, context.high, weights)
    restored = model.decode_context(context, correction, checkpoint_suffix=True)
    reconstruction = F.l1_loss(restored.float(), clean.float())
    loss = reconstruction + router_weight * router_loss
    metrics.update(model.adapter_diagnostics())
    metrics.update({"cart_reconstruction_loss": reconstruction,
                    "cart_residual_router_loss": router_loss,
                    "cart_residual_stage": degraded.new_tensor(0 if warmup else 2 if joint else 1)})
    return loss, metrics
