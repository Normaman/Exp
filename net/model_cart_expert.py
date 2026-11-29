"""Task- and frequency-conditioned FreRefine experts at AdaIR's fre2 scale.

Experts own independent copies of FreRefine. Training uses hard Gumbel
selection with a dense straight-through gradient; evaluation dispatches only
the selected experts. This adapts CART's routing idea, rather than its blocks.
"""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_cart import AdaIR as MaskAdaIR
from net.model_cart import CartFreModule, TASK_FAMILY_NAMES, TaskFeatureEncoder
from net.model_original import FreRefine


class RoutedFreRefine(nn.Module):
    def __init__(self, dim: int, task_dim: int = 64,
                 num_experts: int = 4, top_k: int = 1):
        super().__init__()
        if num_experts < 2 or not 1 <= top_k <= num_experts:
            raise ValueError("Require at least two experts and 1 <= top_k <= num_experts")
        self.num_experts = num_experts
        self.top_k = top_k
        prototype = FreRefine(dim)
        self.experts = nn.ModuleList(deepcopy(prototype) for _ in range(num_experts))
        self.router = nn.Sequential(
            nn.LayerNorm(task_dim + 2 * dim),
            nn.Linear(task_dim + 2 * dim, max(task_dim, 32)),
            nn.GELU(),
            nn.Linear(max(task_dim, 32), num_experts),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.temperature = 2.5
        self.latest_probabilities: torch.Tensor | None = None
        self.latest_weights: torch.Tensor | None = None
        self.latest_indices: torch.Tensor | None = None
        self.latest_balance_loss: torch.Tensor | None = None
        self.latest_disagreement: torch.Tensor | None = None

    def _selection(self, logits: torch.Tensor):
        logits = logits.float()
        probabilities = logits.softmax(dim=1)
        if self.training:
            uniform = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            noisy_logits = logits - (-uniform.log()).log()
            soft_weights = (noisy_logits / self.temperature).softmax(dim=1)
            indices = noisy_logits.topk(self.top_k, dim=1).indices
        else:
            soft_weights = probabilities
            indices = logits.topk(self.top_k, dim=1).indices
        selected = torch.zeros_like(probabilities).scatter_(1, indices, 1.0)
        hard_weights = soft_weights * selected
        hard_weights = hard_weights / hard_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        weights = (
            hard_weights.detach() + (soft_weights - soft_weights.detach())
            if self.training else hard_weights
        )
        # Hard dispatch fractions are detached; probabilities keep router gradients.
        load = selected.mean(dim=0) / self.top_k
        self.latest_balance_loss = self.num_experts * (
            probabilities.mean(dim=0) * load.detach()
        ).sum()
        self.latest_probabilities = probabilities
        self.latest_weights = hard_weights.detach()
        self.latest_indices = indices.detach()
        return weights, indices

    def _router_logits(self, low: torch.Tensor, high: torch.Tensor,
                       task_feature: torch.Tensor) -> torch.Tensor:
        descriptor = torch.cat((
            task_feature, low.mean(dim=(2, 3)), high.mean(dim=(2, 3)),
        ), dim=1)
        return self.router(descriptor)

    def forward(self, low: torch.Tensor, high: torch.Tensor,
                task_feature: torch.Tensor) -> torch.Tensor:
        weights, indices = self._selection(self._router_logits(low, high, task_feature))
        if self.training:
            # Evaluate all experts for the dense surrogate gradient, but only
            # Top-K outputs contribute to the actual forward value.
            candidates = torch.stack([expert(low, high) for expert in self.experts], dim=1)
            # Diagnostic only: normalized between-expert variance, not a loss
            # that rewards differences irrespective of restoration quality.
            with torch.no_grad():
                values = candidates.detach().float()
                self.latest_disagreement = values.var(dim=1, unbiased=False).mean() / (
                    values.square().mean().clamp_min(1e-8)
                )
            return (candidates * weights.to(candidates.dtype)[:, :, None, None, None]).sum(dim=1)

        self.latest_disagreement = None  # Do not evaluate unselected experts for diagnostics.
        output = torch.zeros_like(low)
        for index, expert in enumerate(self.experts):
            sample_indices = (indices == index).any(dim=1).nonzero(as_tuple=True)[0]
            if sample_indices.numel() == 0:
                continue
            restored = expert(low[sample_indices], high[sample_indices])
            scale = weights[sample_indices, index].to(restored.dtype)[:, None, None, None]
            output.index_add_(0, sample_indices, (restored * scale).to(output.dtype))
        return output


class ExpertFreModule(CartFreModule):
    def __init__(self, dim: int, num_heads: int, bias: bool, in_dim: int,
                 task_dim: int, num_experts: int, top_k: int):
        super().__init__(dim, num_heads, bias, in_dim, "mask", task_dim)
        self.frequency_refine = RoutedFreRefine(dim, task_dim, num_experts, top_k)

    def forward(self, x: torch.Tensor, y: torch.Tensor,
                task_feature: torch.Tensor | None = None) -> torch.Tensor:
        if task_feature is None:
            raise RuntimeError("Frequency expert routing requires the bottleneck task feature")
        image = F.interpolate(x, y.shape[-2:], mode="bilinear", align_corners=False)
        high, low = self.fft(image)
        high = self.channel_cross_l(high, y)
        low = self.channel_cross_h(low, y)
        aggregate = self.frequency_refine(low, high, task_feature)
        output = self.channel_cross_agg(y, aggregate)
        # Preserve pretrained residual scales; replacing them by '+ y' would
        # change the baseline even when all experts contain identical weights.
        return output * self.para1 + y * self.para2


class AdaIR(MaskAdaIR):
    def __init__(self, inp_channels: int = 3, out_channels: int = 3,
                 dim: int = 48, num_blocks: list[int] = [4, 6, 6, 8],
                 num_refinement_blocks: int = 4, heads: list[int] = [1, 2, 4, 8],
                 ffn_expansion_factor: float = 2.66, bias: bool = False,
                 LayerNorm_type: str = "WithBias", decoder: bool = True,
                 task_dim: int = 64, num_experts: int = 4, top_k: int = 1):
        super().__init__(
            inp_channels=inp_channels, out_channels=out_channels, dim=dim,
            num_blocks=num_blocks, num_refinement_blocks=num_refinement_blocks,
            heads=heads, ffn_expansion_factor=ffn_expansion_factor, bias=bias,
            LayerNorm_type=LayerNorm_type, decoder=decoder,
            conditioning="mask", task_dim=task_dim,
        )
        self.fre2 = ExpertFreModule(dim * 4, heads[2], bias, inp_channels,
                                    task_dim, num_experts, top_k)
        self.task_feature = TaskFeatureEncoder(dim * 8, task_dim)
        self.task_classifier = nn.Linear(task_dim, len(TASK_FAMILY_NAMES))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        state = state_dict.copy()
        prefix = "fre2.frequency_refine."
        old_keys = [key for key in state if key.startswith(prefix)
                    and not key.startswith((prefix + "experts.", prefix + "router."))]
        if old_keys:
            if any(key.startswith(prefix + "experts.") for key in state):
                raise RuntimeError("Checkpoint contains both single-fusion and expert-fusion weights")
            for key in old_keys:
                value = state.pop(key)
                suffix = key[len(prefix):]
                for index in range(self.fre2.frequency_refine.num_experts):
                    state[f"{prefix}experts.{index}.{suffix}"] = value.clone()
        return super().load_state_dict(state, strict=strict, assign=assign)

    @staticmethod
    def is_adapter_parameter(name: str) -> bool:
        # Cloned fusion weights use the same learning rate as the corresponding
        # single-fusion baseline; task encoder/router/cutoffs use the new-module LR.
        return MaskAdaIR.is_adapter_parameter(name) or name.startswith("fre2.frequency_refine.router.")

    @classmethod
    def allowed_missing_from_original(cls) -> tuple[str, ...]:
        return super().allowed_missing_from_original() + ("fre2.frequency_refine.router.",)

    def set_router_temperature(self, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError("Router temperature must be positive")
        self.fre2.frequency_refine.temperature = float(temperature)

    def router_balance_loss(self) -> torch.Tensor:
        loss = self.fre2.frequency_refine.latest_balance_loss
        if loss is None:
            raise RuntimeError("Router balance loss is unavailable before a forward pass")
        return loss

    def routing_diagnostics(self, family_targets: torch.Tensor,
                            prefix: str = "cart") -> dict[str, tuple[torch.Tensor, int]]:
        weights = self.fre2.frequency_refine.latest_weights
        if weights is None:
            return {}
        result = {}
        for family, name in enumerate(TASK_FAMILY_NAMES):
            selected = family_targets == family
            count = int(selected.sum().item())
            if not count:
                continue
            for expert in range(weights.shape[1]):
                result[f"{prefix}_route_{name}_expert{expert}"] = (
                    weights[selected, expert].mean(), count,
                )
        return result

    def adapter_diagnostics(self) -> dict[str, torch.Tensor]:
        result = super().adapter_diagnostics()
        fusion = self.fre2.frequency_refine
        if fusion.latest_probabilities is not None:
            probabilities = fusion.latest_probabilities.detach()
            result["cart_router_entropy"] = -(
                probabilities * probabilities.clamp_min(1e-8).log()
            ).sum(dim=1).mean()
            result["cart_router_temperature"] = probabilities.new_tensor(fusion.temperature)
            for index in range(fusion.num_experts):
                result[f"cart_expert_load_{index}"] = (
                    fusion.latest_indices == index
                ).float().sum(dim=1).mean() / fusion.top_k
                result[f"cart_router_probability_{index}"] = probabilities[:, index].mean()
        return result
