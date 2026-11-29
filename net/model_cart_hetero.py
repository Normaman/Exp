"""CART-inspired heterogeneous frequency recovery experts for AdaIR.

This is not a CART reproduction. Each expert preserves an independently
trainable pretrained FreRefine and adds a zero-initialized correction with a
different receptive-field/band bias. Task labels never enter inference.
"""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.model_cart import AdaIR as MaskAdaIR
from net.model_cart import TASK_FAMILY_NAMES
from net.model_cart_expert import AdaIR as HomogeneousAdaIR
from net.model_cart_expert import ExpertFreModule, RoutedFreRefine
from net.model_original import FreRefine, LayerNorm


EXPERT_KINDS = ("general", "detail", "context", "direction")
WIDTH_RATIOS = (0.25, 0.5, 0.75, 1.0)


class FrequencyCorrection(nn.Module):
    def __init__(self, dim: int, hidden: int, kind: str):
        super().__init__()
        if kind not in EXPERT_KINDS:
            raise ValueError(f"Unknown frequency expert kind: {kind}")
        self.kind = kind
        self.norm = LayerNorm(2 * dim, "WithBias")
        self.project_in = nn.Conv2d(2 * dim, hidden, 1)
        if kind == "direction":
            self.spatial = nn.ModuleList([
                nn.Conv2d(hidden, hidden, (1, 7), padding=(0, 3), groups=hidden),
                nn.Conv2d(hidden, hidden, (7, 1), padding=(3, 0), groups=hidden),
            ])
        else:
            dilation = 3 if kind == "context" else 1
            self.spatial = nn.Conv2d(
                hidden, hidden, 3, padding=dilation, dilation=dilation, groups=hidden,
            )
        self.project_out = nn.Conv2d(hidden, dim, 1)
        # Do not also zero a residual gate: that would block correction learning.
        nn.init.zeros_(self.project_out.weight)
        nn.init.zeros_(self.project_out.bias)

    def forward(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        if self.kind == "general":
            first, second = low, high
        elif self.kind == "context":
            first = F.avg_pool2d(low, 5, stride=1, padding=2, count_include_pad=False)
            second = low
        else:
            first = high
            second = high - F.avg_pool2d(
                high, 3, stride=1, padding=1, count_include_pad=False,
            )
        features = F.gelu(self.project_in(self.norm(torch.cat((first, second), dim=1))))
        if self.kind == "direction":
            features = (self.spatial[0](features) + self.spatial[1](features)) * 0.5
        else:
            features = self.spatial(features)
        return self.project_out(F.gelu(features))


class FrequencyRecoveryExpert(FreRefine):
    """Keep original state-key names so official fusion weights can be cloned."""

    def __init__(self, dim: int, hidden: int, kind: str):
        super().__init__(dim)
        self.correction = FrequencyCorrection(dim, hidden, kind)
        self.latest_correction_rms: torch.Tensor | None = None

    def forward(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        correction = self.correction(low, high)
        self.latest_correction_rms = correction.detach().float().square().mean().sqrt()
        return super().forward(low, high) + 0.1 * correction


class HeterogeneousFreRefine(RoutedFreRefine):
    def __init__(self, dim: int, task_dim: int, top_k: int, heterogeneous: bool):
        super().__init__(dim, task_dim, num_experts=4, top_k=top_k)
        prototype = deepcopy(self.experts[0].state_dict())
        self.experts = nn.ModuleList([
            FrequencyRecoveryExpert(
                dim, max(8, int(dim * ratio)), kind if heterogeneous else "general",
            )
            for kind, ratio in zip(EXPERT_KINDS, WIDTH_RATIOS)
        ])
        for expert in self.experts:
            expert.load_state_dict(prototype, strict=False)


class AdaIR(HomogeneousAdaIR):
    def __init__(self, inp_channels: int = 3, out_channels: int = 3,
                 dim: int = 48, num_blocks: list[int] = [4, 6, 6, 8],
                 num_refinement_blocks: int = 4, heads: list[int] = [1, 2, 4, 8],
                 ffn_expansion_factor: float = 2.66, bias: bool = False,
                 LayerNorm_type: str = "WithBias", decoder: bool = True,
                 task_dim: int = 64, num_experts: int = 4, top_k: int = 2,
                 expert_scales: tuple[str, ...] = ("fre2",),
                 heterogeneous: bool = True):
        if num_experts != 4:
            raise ValueError("Heterogeneous/capacity controls require exactly four experts")
        if expert_scales not in {("fre2",), ("fre2", "fre3")}:
            raise ValueError("Supported expert scales: ('fre2',) or ('fre2', 'fre3')")
        super().__init__(
            inp_channels=inp_channels, out_channels=out_channels, dim=dim,
            num_blocks=num_blocks, num_refinement_blocks=num_refinement_blocks,
            heads=heads, ffn_expansion_factor=ffn_expansion_factor, bias=bias,
            LayerNorm_type=LayerNorm_type, decoder=decoder, task_dim=task_dim,
            num_experts=num_experts, top_k=top_k,
        )
        self.expert_scales = expert_scales
        for name in expert_scales:
            channels = dim * (4 if name == "fre2" else 2)
            module = ExpertFreModule(channels, heads[2], bias, inp_channels,
                                     task_dim, num_experts, top_k)
            module.frequency_refine = HeterogeneousFreRefine(
                channels, task_dim, top_k, heterogeneous,
            )
            setattr(self, name, module)

    def _fusions(self):
        return ((name, getattr(self, name).frequency_refine) for name in self.expert_scales)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        state = state_dict.copy()
        for name in self.expert_scales:
            prefix = f"{name}.frequency_refine."
            old_keys = [key for key in state if key.startswith(prefix)
                        and not key.startswith((prefix + "experts.", prefix + "router."))]
            if old_keys:
                if any(key.startswith(prefix + "experts.") for key in state):
                    raise RuntimeError("Checkpoint mixes single-fusion and expert-fusion weights")
                for key in old_keys:
                    value = state.pop(key)
                    for index in range(4):
                        state[f"{prefix}experts.{index}.{key[len(prefix):]}"] = value.clone()
        return MaskAdaIR.load_state_dict(self, state, strict=strict, assign=assign)

    @staticmethod
    def is_adapter_parameter(name: str) -> bool:
        return MaskAdaIR.is_adapter_parameter(name) or (
            name.startswith(("fre2.frequency_refine.", "fre3.frequency_refine."))
            and (".router." in name or ".correction." in name)
        )

    @classmethod
    def allowed_missing_from_original(cls) -> tuple[str, ...]:
        return MaskAdaIR.allowed_missing_from_original() + tuple(
            prefix
            for scale in ("fre2", "fre3")
            for prefix in (
                f"{scale}.frequency_refine.router.",
                *(f"{scale}.frequency_refine.experts.{i}.correction." for i in range(4)),
            )
        )

    def set_router_temperature(self, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError("Router temperature must be positive")
        for _, fusion in self._fusions():
            fusion.temperature = float(temperature)

    def router_balance_loss(self) -> torch.Tensor:
        losses = [fusion.latest_balance_loss for _, fusion in self._fusions()]
        if any(loss is None for loss in losses):
            raise RuntimeError("Router balance loss requires a forward pass at every scale")
        # Adding a scale must not silently double the auxiliary loss strength.
        return torch.stack(losses).mean()

    def routing_diagnostics(self, family_targets: torch.Tensor,
                            prefix: str = "cart") -> dict[str, tuple[torch.Tensor, int]]:
        result = {}
        for scale, fusion in self._fusions():
            weights = fusion.latest_weights
            if weights is None:
                continue
            for family, name in enumerate(TASK_FAMILY_NAMES):
                selected = family_targets == family
                count = int(selected.sum().item())
                if count:
                    for expert in range(4):
                        result[f"{prefix}_route_{name}_{scale}_expert{expert}"] = (
                            weights[selected, expert].mean(), count,
                        )
        return result

    def adapter_diagnostics(self) -> dict[str, torch.Tensor]:
        result = MaskAdaIR.adapter_diagnostics(self)
        for scale, fusion in self._fusions():
            if fusion.latest_probabilities is None:
                continue
            probabilities = fusion.latest_probabilities.detach()
            result[f"cart_router_entropy_{scale}"] = -(
                probabilities * probabilities.clamp_min(1e-8).log()
            ).sum(dim=1).mean()
            result[f"cart_router_temperature_{scale}"] = probabilities.new_tensor(fusion.temperature)
            sorted_probs = probabilities.sort(dim=1, descending=True).values
            result[f"cart_router_topk_margin_{scale}"] = (
                sorted_probs[:, fusion.top_k - 1] - sorted_probs[:, fusion.top_k]
            ).mean() if fusion.top_k < 4 else probabilities.new_zeros(())
            if fusion.latest_disagreement is not None:
                result[f"cart_expert_disagreement_{scale}"] = fusion.latest_disagreement
            for index, expert in enumerate(fusion.experts):
                result[f"cart_expert_load_{scale}_{index}"] = (
                    fusion.latest_indices == index
                ).float().sum(dim=1).mean() / fusion.top_k
                result[f"cart_router_probability_{scale}_{index}"] = probabilities[:, index].mean()
                # RMS only represents experts actually dispatched in this batch.
                if (fusion.latest_indices == index).any() and expert.latest_correction_rms is not None:
                    result[f"cart_expert_correction_rms_{scale}_{index}"] = expert.latest_correction_rms
        return result
