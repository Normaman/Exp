"""Read-only router-gradient checks; never accumulate .grad or take optimizer steps."""

from __future__ import annotations

import torch


def router_gradient_report(reconstruction_loss, balance_loss, named_parameters,
                           balance_weights=(0.0, 1e-7, 0.01)):
    """Compare each head's actual L1 gradient with weighted balance gradients.

    Use FP32 losses/backprop for diagnostics: unscaled AMP gradients may
    underflow and make a ratio misleading. The caller owns the forward graph
    and must release it between batches. This helper does not write .grad.
    """
    pairs = list(named_parameters)
    if not pairs:
        raise ValueError("No trainable router parameters supplied")
    weights = [float(weight) for weight in balance_weights]
    if any(not 0 <= weight < float("inf") for weight in weights):
        raise ValueError("Balance diagnostic weights must be finite/nonnegative")
    parameters = [parameter for _, parameter in pairs]
    reconstruction_grads = torch.autograd.grad(
        reconstruction_loss, parameters, retain_graph=True, allow_unused=True,
    )
    balance_grads = torch.autograd.grad(
        balance_loss, parameters, retain_graph=True, allow_unused=True,
    )
    result = []
    for (name, parameter), rec_grad, balance_grad in zip(pairs, reconstruction_grads, balance_grads):
        rec = torch.zeros_like(parameter) if rec_grad is None else rec_grad.detach().float()
        bal = torch.zeros_like(parameter) if balance_grad is None else balance_grad.detach().float()
        rec_norm, bal_norm = float(rec.norm()), float(bal.norm())
        if not torch.isfinite(rec).all() or not torch.isfinite(bal).all():
            raise ValueError(f"Non-finite diagnostic gradient for {name}")
        for weight in weights:
            weighted_norm = weight * bal_norm
            # An absent direction/zero reconstruction norm is undefined, not a
            # fabricated zero cosine or a finite ratio made with an arbitrary eps.
            result.append({
                "head": name, "balance_weight": weight,
                "reconstruction_grad_norm": rec_norm,
                "weighted_balance_grad_norm": weighted_norm,
                "balance_to_reconstruction_ratio": weighted_norm / rec_norm if rec_norm > 0 else None,
                "gradient_cosine": float(torch.nn.functional.cosine_similarity(
                    rec.flatten(), bal.flatten(), dim=0, eps=1e-20,
                )) if rec_norm > 0 and weighted_norm > 0 else None,
            })
    return result
