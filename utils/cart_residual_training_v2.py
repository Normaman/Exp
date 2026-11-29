"""Fix bypass starvation without removing the safety bypass or using test GT."""

from dataclasses import fields

import torch
from torch.nn import functional as F

from net.model_cart_residual import ResidualContext
from utils.cart_residual_training import cyclic_assignments, fair_winners


def independent_quality_targets(single_errors, mixture_error, base_error, cyclic,
                                minimum_gain=1e-4):
    """Expert ranking excludes bypass; binary gate supervises ACTUAL Top-2.

    Ignore ambiguous gains within +/-minimum_gain rather than giving the base
    a shared soft-label advantage. Expert classification uses only samples
    whose best single expert improves beyond that threshold.
    """
    relative = (base_error[:, None] - single_errors) / base_error[:, None].clamp_min(1e-12)
    winner = fair_winners(single_errors, cyclic)
    expert_valid = relative.max(dim=1).values.gt(minimum_gain)
    mixture_gain = (base_error - mixture_error) / base_error.clamp_min(1e-12)
    gate_valid = mixture_gain.abs().gt(minimum_gain)
    return winner, expert_valid, mixture_gain.gt(minimum_gain).float(), gate_valid


def fp32_context(context):
    return ResidualContext(**{field.name: getattr(context, field.name).float()
                              for field in fields(ResidualContext)})


@torch.no_grad()
def score_candidates(model, context, clean, ungated):
    # The common prefix can have been computed under AMP. Promote that SAME
    # cached prefix for all candidates and disable AMP on scoring suffixes.
    # This is FP32 comparative scoring, not a full FP32 re-encoded prediction.
    with torch.autocast(device_type=clean.device.type, enabled=False):
        scoring = fp32_context(context)
        bank = model.residual_bank
        base = model.decode_context(scoring, torch.zeros_like(scoring.low))
        base_error = (base - clean.float()).square().mean((1, 2, 3))
        errors = []
        mixture = torch.zeros_like(scoring.low)
        for index, expert in enumerate(bank.experts):
            delta = bank.scale * expert(scoring.low, scoring.high)
            output = model.decode_context(scoring, delta)
            errors.append((output - clean.float()).square().mean((1, 2, 3)))
            mixture = mixture + delta * ungated[:, index].float()[:, None, None, None]
        output = model.decode_context(scoring, mixture)
        mixture_error = (output - clean.float()).square().mean((1, 2, 3))
        return torch.stack(errors, dim=1), mixture_error, base_error


def residual_training_loss_v2(model, degraded, clean, *, epoch, step,
                              warmup_epochs=3, specialize_epochs=6,
                              router_weight=.01, expert_aux_weight=.5):
    if expert_aux_weight <= 0:
        raise ValueError("V2 requires a positive persistent expert reconstruction weight")
    bank = model.residual_bank
    context = model.encode_context(degraded)
    weights, ungated, expert_logits, benefit_logits = model.factor_weights(context)
    batch, count = degraded.shape[0], len(bank.experts)
    cyclic = cyclic_assignments(batch, step, count, degraded.device)
    warmup, joint = epoch < warmup_epochs, epoch >= warmup_epochs + specialize_epochs
    expert_ce = expert_logits.new_zeros((), dtype=torch.float32)
    gate_bce = benefit_logits.new_zeros((), dtype=torch.float32)
    selected = cyclic
    diagnostics = {}
    if not warmup:
        errors, mixture_error, base_error = score_candidates(model, context, clean, ungated.detach())
        winner, expert_valid, gate_target, gate_valid = independent_quality_targets(
            errors, mixture_error, base_error, cyclic)
        exploration = (torch.arange(batch, device=degraded.device) + step * batch) % 5 == 0
        selected = torch.where(exploration, cyclic, winner)
        # Both heads are supervised independently. Neither expert's targets nor
        # logits compete with a universally applicable fifth "base" class.
        if expert_valid.any():
            expert_ce = F.cross_entropy(expert_logits.float()[expert_valid], winner[expert_valid])
        if gate_valid.any():
            gate_bce = F.binary_cross_entropy_with_logits(
                benefit_logits.float()[gate_valid], gate_target[gate_valid])
        oracle = torch.minimum(base_error, errors.min(dim=1).values)
        diagnostics.update({
            "cart_residual_oracle_gain_db": (10 * (base_error.clamp_min(1e-12) / oracle.clamp_min(1e-12)).log10()).mean(),
            "cart_residual_mixture_gain_db": (10 * (base_error.clamp_min(1e-12) / mixture_error.clamp_min(1e-12)).log10()).mean(),
            "cart_residual_expert_label_fraction": expert_valid.float().mean(),
            "cart_residual_gate_label_fraction": gate_valid.float().mean(),
            "cart_residual_gate_positive_fraction": (gate_target * gate_valid).sum() / gate_valid.sum().clamp_min(1),
        })

    # This path ALWAYS runs, including all-bypass joint batches. Maintain
    # winner-driven updates and 20% cyclic exposure independently of deployment.
    assigned = F.one_hot(selected, count).to(context.low.dtype)
    auxiliary_delta = bank.correction(context.low, context.high, assigned)
    auxiliary_output = model.decode_context(context, auxiliary_delta, checkpoint_suffix=True)
    expert_l1 = F.l1_loss(auxiliary_output.float(), clean.float())
    if joint:
        delta = bank.correction(context.low, context.high, weights)
        current = model.decode_context(context, delta, checkpoint_suffix=True)
        reconstruction = F.l1_loss(current.float(), clean.float())
        reconstruction_total = reconstruction + expert_aux_weight * expert_l1
    else:
        reconstruction = expert_l1
        reconstruction_total = expert_l1
    loss = reconstruction_total + router_weight * (expert_ce + gate_bce)
    diagnostics.update(model.adapter_diagnostics())
    diagnostics.update({
        "cart_reconstruction_loss": reconstruction,
        "cart_residual_expert_aux_loss": expert_l1,
        "cart_residual_expert_aux_weight": reconstruction.new_tensor(expert_aux_weight if joint else 1.),
        "cart_residual_expert_ce": expert_ce,
        "cart_residual_gate_bce": gate_bce,
        "cart_residual_stage": reconstruction.new_tensor(0 if warmup else 2 if joint else 1),
        "cart_residual_bypass_fraction": weights[:, 0].detach().mean(),
    })
    for index in range(count):
        diagnostics[f"cart_residual_assigned_{index}"] = assigned[:, index].float().mean()
    return loss, diagnostics
