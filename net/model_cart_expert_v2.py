"""Continue the successful single-fre2 homogeneous experts, not the hetero model.

Separate deterministic Top-K deployment from dense expert warmup and annealed
exploration. Optional zero-initialized band statistics augment the old router
without changing the initial output of a previously trained checkpoint.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from net.model_cart import AdaIR as MaskAdaIR
from net.model_cart_expert import AdaIR as PreviousAdaIR
from net.model_cart_expert import RoutedFreRefine


class StableRoutedFreRefine(RoutedFreRefine):
    def __init__(self, dim: int, task_dim: int = 64, num_experts: int = 4,
                 top_k: int = 2, band_statistics: bool = True):
        super().__init__(dim, task_dim, num_experts, top_k)
        self.dense_warmup = False
        self.noise_scale = 0.0
        self.latest_selection_agreement: torch.Tensor | None = None
        if band_statistics:
            # Magnitudes and variances retain evidence that signed GAP can lose.
            self.band_router = nn.Sequential(
                nn.LayerNorm(4 * dim),
                nn.Linear(4 * dim, max(task_dim, 32)),
                nn.GELU(),
                nn.Linear(max(task_dim, 32), num_experts),
            )
            nn.init.zeros_(self.band_router[-1].weight)
            nn.init.zeros_(self.band_router[-1].bias)
        else:
            self.band_router = None

    def _router_logits(self, low, high, task_feature):
        logits = super()._router_logits(low, high, task_feature)
        if self.band_router is None:
            return logits
        # Compute variance in FP32 under AMP, including 1x1/small feature maps.
        descriptors = []
        for band in (low, high):
            values = band.float()
            descriptors.extend((
                values.abs().mean(dim=(2, 3)).log1p(),
                values.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt().log1p(),
            ))
        return logits + self.band_router(torch.cat(descriptors, dim=1))

    def _selection(self, logits):
        logits = logits.float()
        probabilities = logits.softmax(dim=1)
        clean_indices = logits.topk(self.top_k, dim=1).indices
        if self.training and self.dense_warmup:
            weights = (logits / self.temperature).softmax(dim=1)
            indices = torch.arange(self.num_experts, device=logits.device).expand(logits.shape[0], -1)
            # Dense training actually updates every expert; do not fabricate
            # Top-K load statistics while the forward value is dense.
            self.latest_balance_loss = self.num_experts * probabilities.mean(dim=0).square().sum()
            self.latest_selection_agreement = None
        else:
            routed_logits = logits
            if self.training and self.noise_scale > 0:
                uniform = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                routed_logits = logits - self.noise_scale * (-uniform.log()).log()
            indices = routed_logits.topk(self.top_k, dim=1).indices
            # Once exploration is gone, train with the deployed mixture weights
            # as well as the deployed ranking, independently of warmup tau.
            effective_temperature = self.temperature if self.noise_scale > 0 else 1.0
            soft_weights = (routed_logits / effective_temperature).softmax(dim=1) if self.training else probabilities
            selected = torch.zeros_like(probabilities).scatter_(1, indices, 1.0)
            hard_weights = soft_weights * selected
            hard_weights = hard_weights / hard_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
            weights = hard_weights.detach() + (soft_weights - soft_weights.detach()) if self.training else hard_weights
            load = selected.mean(dim=0) / self.top_k
            self.latest_balance_loss = self.num_experts * (
                probabilities.mean(dim=0) * load.detach()
            ).sum()
            self.latest_selection_agreement = (
                (indices[:, :, None] == clean_indices[:, None, :]).any(dim=2)
            ).float().mean().detach()
        self.latest_probabilities = probabilities
        self.latest_weights = weights.detach()
        self.latest_indices = indices.detach()
        return weights, indices


class AdaIR(PreviousAdaIR):
    def __init__(self, inp_channels=3, out_channels=3, dim=48,
                 num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
                 heads=[1, 2, 4, 8], ffn_expansion_factor=2.66, bias=False,
                 LayerNorm_type="WithBias", decoder=True, task_dim=64,
                 num_experts=4, top_k=2, band_statistics=True):
        super().__init__(
            inp_channels=inp_channels, out_channels=out_channels, dim=dim,
            num_blocks=num_blocks, num_refinement_blocks=num_refinement_blocks,
            heads=heads, ffn_expansion_factor=ffn_expansion_factor, bias=bias,
            LayerNorm_type=LayerNorm_type, decoder=decoder, task_dim=task_dim,
            num_experts=num_experts, top_k=top_k,
        )
        previous = self.fre2.frequency_refine
        fusion = StableRoutedFreRefine(dim * 4, task_dim, num_experts, top_k, band_statistics)
        fusion.load_state_dict(previous.state_dict(), strict=False)
        self.fre2.frequency_refine = fusion

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        prefix = "fre2.frequency_refine."
        # Only remap genuine legacy FreRefine keys; a native band's router
        # must never be mistaken for a single-fusion weight.
        legacy = [key for key in state if key.startswith(tuple(
            prefix + name for name in ("SpatialGate.", "ChannelGate.", "proj.")
        ))]
        if legacy:
            if any(key.startswith(prefix + "experts.") for key in state):
                raise RuntimeError("Checkpoint mixes single-fusion and expert-fusion weights")
            for key in legacy:
                value = state.pop(key)
                for index in range(self.fre2.frequency_refine.num_experts):
                    state[f"{prefix}experts.{index}.{key[len(prefix):]}"] = value.clone()
        return MaskAdaIR.load_state_dict(self, state, strict=strict, assign=assign)

    @staticmethod
    def is_adapter_parameter(name):
        return PreviousAdaIR.is_adapter_parameter(name) or name.startswith(
            "fre2.frequency_refine.band_router."
        )

    @classmethod
    def allowed_missing_from_original(cls):
        return PreviousAdaIR.allowed_missing_from_original() + ("fre2.frequency_refine.band_router.",)

    def set_routing_progress(self, epoch: int, dense_epochs: int,
                             noise_scale: float, noise_anneal_epochs: int):
        if min(epoch, dense_epochs, noise_anneal_epochs) < 0 or not math.isfinite(noise_scale) or noise_scale < 0:
            raise ValueError("Routing epoch counts and noise scale must be finite/nonnegative")
        fusion = self.fre2.frequency_refine
        fusion.dense_warmup = epoch < dense_epochs
        sparse_epoch = max(epoch - dense_epochs, 0)
        # Unlike temperature, this actually reduces noise before hard ranking.
        progress = min(sparse_epoch / max(noise_anneal_epochs, 1), 1.0)
        fusion.noise_scale = noise_scale * (1.0 - progress) if noise_anneal_epochs > 0 else 0.0

    def adapter_diagnostics(self):
        result = super().adapter_diagnostics()
        fusion = self.fre2.frequency_refine
        if fusion.latest_weights is None:
            return result
        reference = fusion.latest_weights
        result["cart_router_noise_scale"] = reference.new_tensor(
            fusion.noise_scale if self.training and not fusion.dense_warmup else 0.0
        )
        result["cart_router_dense_training"] = reference.new_tensor(float(self.training and fusion.dense_warmup))
        result["cart_expert_active_weights"] = (reference > 0).float().sum(dim=1).mean()
        if fusion.latest_disagreement is not None:
            result["cart_expert_disagreement"] = fusion.latest_disagreement
        if fusion.latest_selection_agreement is not None:
            result["cart_router_selection_agreement"] = fusion.latest_selection_agreement
        for index in range(fusion.num_experts):
            result[f"cart_expert_load_{index}"] = (
                fusion.latest_indices == index
            ).float().sum(dim=1).mean() / fusion.latest_indices.shape[1]
        return result
