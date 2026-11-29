"""Star residual V2: independent benefit gate and four-way expert selection.

The old five-way model is kept unchanged. A hard inference bypass is retained,
but training maintains a separate expert reconstruction path even when bypassed.
"""

import torch
from torch import nn
from torch.nn import functional as F

from net.model_cart_residual_star import AdaIR as StarAdaIR


class FactoredQualityRouter(nn.Module):
    def __init__(self, old_router):
        super().__init__()
        # The same descriptors/trunk and total head width as the old five-way
        # head; keep total new-parameter count unchanged for this comparison.
        self.trunk = nn.Sequential(*list(old_router.children())[:-1])
        hidden = old_router[-1].in_features
        self.expert_head = nn.Linear(hidden, 4)
        self.benefit_head = nn.Linear(hidden, 1)
        for head in (self.expert_head, self.benefit_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, descriptor):
        hidden = self.trunk(descriptor)
        return self.expert_head(hidden), self.benefit_head(hidden).squeeze(1)


class AdaIR(StarAdaIR):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, residual_mode="routed", **kwargs)
        self.residual_bank.router = FactoredQualityRouter(self.residual_bank.router)
        self.latest_benefit_probability = None
        self.latest_ungated_weights = None
        self.configure_residual_trainability()

    def factor_logits(self, context):
        # Same frozen task cue and low/high energy statistics as V1.
        descriptors = []
        for band in (context.low, context.high):
            values = band.float()
            descriptors.extend((values.abs().mean((2, 3)).log1p(),
                                values.var((2, 3), unbiased=False).add(1e-6).sqrt().log1p()))
        return self.residual_bank.router(torch.cat((context.task.float(), *descriptors), dim=1))

    def factor_weights(self, context):
        expert_logits, benefit_logits = self.factor_logits(context)
        values, indices = expert_logits.float().topk(2, dim=1)
        expert_weights = torch.zeros_like(expert_logits, dtype=torch.float32).scatter(
            1, indices, values.softmax(dim=1))
        probability = benefit_logits.float().sigmoid()
        # Exactly 0.5 (including initialization) means bypass, not arbitrary
        # tie-breaking among a base class and four expert classes.
        active = probability.gt(.5).to(expert_weights.dtype)
        weights = torch.cat(((1 - active)[:, None], expert_weights * active[:, None]), dim=1)
        self.latest_benefit_probability = probability.detach()
        self.latest_ungated_weights = expert_weights.detach()
        self.residual_bank.latest_weights = weights.detach()
        return weights, expert_weights, expert_logits, benefit_logits

    def forward(self, inp_img, noise_emb=None, task_targets=None):
        del noise_emb, task_targets
        context = self.encode_context(inp_img)
        weights, _, _, _ = self.factor_weights(context)
        delta = self.residual_bank.correction(context.low, context.high, weights)
        return self.decode_context(context, delta, checkpoint_suffix=self.training)

    def adapter_diagnostics(self):
        result = super().adapter_diagnostics()
        if self.latest_benefit_probability is not None:
            result["cart_residual_benefit_probability"] = self.latest_benefit_probability.mean()
        return result

    @torch.no_grad()
    def validation_counterfactuals(self, image, clean):
        """One detached prefix, native + forced mixture + all single experts.

        This is diagnostic only. GT never chooses the deployed prediction or
        checkpoint score. Single-expert oracle is explicitly diagnostic only.
        """
        from utils.cart_expert_audit import image_psnr
        context = self.encode_context(image)
        weights, ungated, _, _ = self.factor_weights(context)
        deployed = self.residual_bank.correction(context.low, context.high, weights)
        forced = self.residual_bank.correction(context.low, context.high, ungated)
        current = self.decode_context(context, deployed)
        base = self.decode_context(context, torch.zeros_like(context.low))
        forced_output = self.decode_context(context, forced)
        base_psnr = image_psnr(base, clean)
        metrics = {
            "val_residual_current_minus_carrier": image_psnr(current, clean) - base_psnr,
            "val_residual_forced_top2_minus_carrier": image_psnr(forced_output, clean) - base_psnr,
            "val_residual_bypass_fraction": weights[:, 0],
        }
        scores = [base_psnr]
        for index, expert in enumerate(self.residual_bank.experts):
            delta = self.residual_bank.scale * expert(context.low, context.high)
            output = self.decode_context(context, delta)
            scores.append(image_psnr(output, clean))
            metrics[f"val_residual_expert{index}_minus_carrier"] = scores[-1] - base_psnr
        metrics["val_residual_best_single_minus_carrier"] = torch.stack(scores).max(dim=0).values - base_psnr
        base_mse = (base.float().clamp(0, 1) - clean.float()).square().mean((1, 2, 3))
        forced_mse = (forced_output.float().clamp(0, 1) - clean.float()).square().mean((1, 2, 3))
        gain = (base_mse - forced_mse) / base_mse.clamp_min(1e-12)
        metrics["val_residual_missed_gain_fraction"] = (weights[:, 0].bool() & gain.gt(1e-4)).float()
        metrics["val_residual_harmful_accept_fraction"] = (weights[:, 0].eq(0) & gain.lt(-1e-4)).float()
        # Return task-conditioned records to the existing validation aggregator
        # separately from these crop-weighted diagnostics (not a five-task macro).
        return current, base, forced_output, metrics
