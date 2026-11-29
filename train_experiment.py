"""Train controlled AdaIR baseline/performance experiments on one data setup."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import lightning.pytorch as pl
import torch
import torch.nn as nn
import torch.optim as optim
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from torch.utils.data import DataLoader

from utils.dataset_utils import AdaIRTrainDataset, TASK_NAMES
from utils.cart_backbone_scope import (
    CART_BACKBONE_SCOPES, cart_backbone_trainable, is_cart_main_backbone_parameter,
    resolve_cart_backbone_scope, validate_cart_backbone_options,
)
from utils.model_factory import MODEL_MODULES, build_model
from utils.cart_residual_training import residual_training_loss
from utils.cart_residual_training_v2 import residual_training_loss_v2
from utils.schedulers import LinearWarmupCosineAnnealingLR
from utils.utility_routing import counterfactual_utility_losses
from utils.utility_routing_v2 import (
    confidence_aware_utility_losses,
    specialist_losses,
)
from utils.utility_routing_v3 import (
    benefit_aware_utility_losses,
    task_specialist_losses,
)
from utils.utility_routing_v5 import (
    EXPERT_NAMES as V5_EXPERT_NAMES,
    GLOBAL_EXPERT_NAMES as V5_GLOBAL_EXPERT_NAMES,
    global_degradation_routing_loss,
    task_separated_specialist_losses,
)
from utils.utility_routing_v6 import (
    EXPERT_NAMES as V6_EXPERT_NAMES,
    GLOBAL_EXPERT_NAMES as V6_GLOBAL_EXPERT_NAMES,
    family_masked_utility_losses,
    global_degradation_routing_loss as global_degradation_routing_loss_v6,
    task_specialized_residual_losses,
)


CART_V2_VARIANTS = frozenset({"cart_expert_stable_top2", "cart_expert_v2_top2", "cart_ablation_experts"})


def default_cart_balance_weight(model_variant: str) -> float:
    # Preserve legacy experiments, but do not let a tiny-batch auxiliary loss
    # dominate reconstruction when continuing the already specialized experts.
    return 0.0 if model_variant in CART_V2_VARIANTS or model_variant.startswith(("cart_residual_", "cart_ablation_")) else 0.01


def make_latest_checkpoint(directory):
    # Installed Lightning saves `last` only after a real top-k save. Therefore
    # save_top_k=0/save_last=True silently produces no checkpoint here. Save
    # one real, fixed-name rolling checkpoint instead: no duplicate link/file.
    return ModelCheckpoint(dirpath=directory, filename="last", monitor=None,
                           every_n_epochs=1, save_top_k=1, save_last=False,
                           save_on_train_epoch_end=True, auto_insert_metric_name=False,
                           enable_version_counter=False)


class CompactCheckpointResume(Callback):
    """Retire old save-only callbacks; reconcile a legacy rolling snapshot.

    Old callback order wrote last.ckpt BEFORE updating the macro callback,
    so its best-file record can be one validation behind. Read only the
    authoritative existing best file's callback metadata; never its weights
    or optimizer into the model, and never rewrite an existing checkpoint.
    """

    def __init__(self, best_callback):
        self.best_callback = best_callback

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        del pl_module
        states = checkpoint.setdefault("callbacks", {})
        active = {callback.state_key for callback in trainer.callbacks}
        for key in list(states):
            if key.startswith("ModelCheckpoint{") and key not in active:
                del states[key]
        best = self.best_callback
        if best is None:
            return
        candidates = list(Path(best.dirpath).glob("best-macro-*.ckpt"))
        if len(candidates) > 1:
            raise RuntimeError("Multiple best-macro files exist; select the authoritative best before resuming")
        previous = states.get(best.state_key, {})
        if not candidates:
            if previous.get("best_model_path"):
                raise RuntimeError("Saved macro-best checkpoint is missing; preserve/recover it before resuming")
            return
        candidate = candidates[0].resolve()
        try:
            payload = torch.load(candidate, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(candidate, map_location="cpu")
        saved = payload.get("callbacks", {}).get(best.state_key)
        if (saved is None or Path(saved.get("best_model_path", "")).resolve() != candidate
                or set(saved.get("best_k_models", {})) != {str(candidate)}):
            raise RuntimeError("Existing macro-best checkpoint has inconsistent callback metadata")
        states[best.state_key] = saved
        print(f"Resuming compact checkpoint policy; macro best preserved: {candidate.name}")


def make_checkpoint_callbacks(directory, *, model_variant, validation_fraction,
                              checkpoint_every=5, policy="compact", resume=False):
    if checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")
    if policy not in {"compact", "legacy"}:
        raise ValueError("Unknown checkpoint policy")
    best = None
    if validation_fraction > 0:
        best = ModelCheckpoint(
            dirpath=directory, filename="best-macro-{epoch:03d}-{val_score:.4f}",
            monitor="val_score", mode="max", save_top_k=1,
            auto_insert_metric_name=False,
            # In compact mode validate/save best before the epoch-end rolling
            # save, so last.ckpt contains up-to-date macro-best bookkeeping.
            save_on_train_epoch_end=False if policy == "compact" else None,
        )
    if policy == "compact":
        callbacks = ([best] if best is not None else []) + [make_latest_checkpoint(directory)]
        if resume:
            callbacks.insert(0, CompactCheckpointResume(best))
        return callbacks
    callbacks = [ModelCheckpoint(
        dirpath=directory, filename=f"{model_variant}-{{epoch:03d}}-{{step}}",
        every_n_epochs=checkpoint_every, save_top_k=-1, save_last=checkpoint_every == 1)]
    if checkpoint_every > 1:
        callbacks.append(make_latest_checkpoint(directory))
    if best is not None:
        callbacks.append(best)
        for family in ("denoise", "derain", "dehaze", "deblur", "enhance"):
            monitor = f"val_delta_psnr_{family}"
            callbacks.append(ModelCheckpoint(
                dirpath=directory, filename=f"best-{family}-{{epoch:03d}}-{{{monitor}:.4f}}",
                monitor=monitor, mode="max", save_top_k=1, auto_insert_metric_name=False))
    return callbacks


def batch_ssim(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return one SSIM value per image for validation checkpoint selection."""
    prediction = prediction.float()
    target = target.float()
    kernel_size = 11
    padding = kernel_size // 2

    def average(image):
        return torch.nn.functional.avg_pool2d(
            torch.nn.functional.pad(
                image, (padding, padding, padding, padding), mode="reflect"
            ),
            kernel_size,
            stride=1,
        )

    mean_prediction = average(prediction)
    mean_target = average(target)
    variance_prediction = average(prediction.square()) - mean_prediction.square()
    variance_target = average(target.square()) - mean_target.square()
    covariance = average(prediction * target) - mean_prediction * mean_target
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    score = (
        (2 * mean_prediction * mean_target + c1)
        * (2 * covariance + c2)
        / (
            (mean_prediction.square() + mean_target.square() + c1)
            * (variance_prediction + variance_target + c2)
        ).clamp_min(1e-12)
    )
    return score.mean(dim=(1, 2, 3))


def load_model_weights(path: Path) -> dict[str, torch.Tensor]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    cleaned = {}
    for key, value in state.items():
        if key.startswith("net."):
            key = key[4:]
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod.") :]
        if isinstance(value, torch.Tensor):
            cleaned[key] = value
    return cleaned


class AdaIRExperiment(pl.LightningModule):
    def __init__(
        self,
        model_variant: str,
        learning_rate: float,
        new_module_learning_rate: float | None,
        warmup_epochs: int,
        warmup_start_lr: float,
        max_epochs: int,
        utility_route_weight: float,
        utility_expert_weight: float,
        utility_balance_weight: float,
        utility_temperature: float,
        utility_temperature_end: float,
        utility_window_size: int,
        utility_minimum_gain: float,
        utility_confidence_scale: float,
        utility_specialist_weight: float,
        utility_diversity_weight: float,
        utility_global_route_weight: float,
        utility_leakage_weight: float,
        specialist_epochs: int,
        router_epochs: int,
        freeze_backbone: bool,
        sampling_strategy: str,
        rain_region_loss_weight: float,
        rain_gradient_loss_weight: float,
        rain_mask_threshold: float,
        rain_mask_dilation: int,
        init_backbone: Path | None,
        v5_focus_weak_experts: bool = False,
        v5_weak_expert_boost: float = 1.0,
        validation_regression_penalty: float = 1.0,
        backbone_train_scope: str = "all",
        adapter_regression_weight: float = 0.0,
        adapter_residual_weight: float = 0.0,
        route_teacher_epochs: int = 0,
        reference_backbone: Path | None = None,
        dcfr_local_route_weight: float = 0.1,
        dcfr_local_tv_weight: float = 0.01,
        dcfr_local_consistency_weight: float = 0.05,
        cart_task_weight: float = 0.01,
        cart_balance_weight: float | None = None,
        cart_train_scope: str = "adapters",
        cart_num_experts: int = 4,
        cart_router_temperature: float = 2.5,
        cart_router_temperature_end: float = 0.7,
        cart_dense_epochs: int = 0,
        cart_router_noise_scale: float = 0.0,
        cart_noise_anneal_epochs: int = 0,
        cart_backbone_scope: str = "legacy",
        cart_backbone_learning_rate: float | None = None,
        cart_residual_warmup_epochs: int = 3,
        cart_residual_specialize_epochs: int = 6,
        cart_residual_router_weight: float = 0.01,
        cart_residual_expert_aux_weight: float = 0.5,
    ):
        super().__init__()
        if cart_balance_weight is None:
            cart_balance_weight = default_cart_balance_weight(model_variant)
        if not math.isfinite(cart_balance_weight) or cart_balance_weight < 0:
            raise ValueError("CART balance weight must be finite/nonnegative")
        validate_cart_backbone_options(
            model_variant, cart_backbone_scope, cart_backbone_learning_rate, freeze_backbone,
        )
        if model_variant.startswith("cart_residual_"):
            if resolve_cart_backbone_scope(cart_backbone_scope, freeze_backbone) != "frozen":
                raise ValueError("Residual experiments require an explicitly frozen carrier")
            if cart_balance_weight != 0:
                raise ValueError("Residual experiments do not use the carrier balance loss")
            if (min(cart_residual_warmup_epochs, cart_residual_specialize_epochs) < 0
                    or not math.isfinite(cart_residual_router_weight) or cart_residual_router_weight < 0):
                raise ValueError("Invalid residual stage lengths/router weight")
            if (model_variant.endswith("_routed")
                    and cart_residual_warmup_epochs + cart_residual_specialize_epochs >= max_epochs):
                raise ValueError("Residual routing requires at least one final joint epoch")
            if model_variant == "cart_residual_star_v2_routed":
                if (not math.isfinite(cart_residual_expert_aux_weight) or cart_residual_expert_aux_weight <= 0
                        or cart_residual_warmup_epochs < 1):
                    raise ValueError("V2 requires positive expert auxiliary weight and at least one warmup epoch")
        self.save_hyperparameters()
        self.net = build_model(model_variant, decoder=True, num_experts=cart_num_experts)
        self.loss_fn = nn.L1Loss()
        # DCFR/CART validation needs a genuinely fixed official reference. Keep it
        # outside the registered module tree so checkpoints do not double in
        # size and optimizers never see its parameters.
        object.__setattr__(self, "_reference_net", None)
        if reference_backbone is not None:
            reference_net = build_model("original", decoder=True)
            incompatible_reference = reference_net.load_state_dict(
                load_model_weights(reference_backbone), strict=True
            )
            if incompatible_reference.missing_keys or incompatible_reference.unexpected_keys:
                raise RuntimeError("Fixed reference checkpoint does not match official AdaIR")
            reference_net.eval().requires_grad_(False)
            object.__setattr__(self, "_reference_net", reference_net)
        if init_backbone is not None:
            incompatible = self.net.load_state_dict(
                load_model_weights(init_backbone), strict=False
            )
            if model_variant.startswith("cart_"):
                allowed_missing_prefixes = self.net.allowed_missing_from_original()
            elif model_variant in {
                "crur",
                "crur_v2",
                "crur_v3",
                "crur_v4",
                "crur_v5",
                "crur_v6",
            }:
                allowed_missing_prefixes = ("utility_router.",)
            elif model_variant in {"dcfr", "dcfr_v2", "dcfr_v3"}:
                allowed_missing_prefixes = (
                    "degradation_prior.",
                    "fre1.adapter.",
                    "fre2.adapter.",
                    "fre3.adapter.",
                    "fre1.expert_bank.",
                    "fre2.expert_bank.",
                    "fre3.expert_bank.",
                    "skip_gate",
                    "local_gate.",
                )
            else:
                allowed_missing_prefixes = ()
            invalid_missing = [
                key
                for key in incompatible.missing_keys
                if not key.startswith(allowed_missing_prefixes)
            ]
            if invalid_missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    "Backbone checkpoint mismatch: "
                    f"missing={invalid_missing}, "
                    f"unexpected={incompatible.unexpected_keys}"
                )
            print(
                f"Initialized {model_variant} from {init_backbone}; "
                f"new parameters={len(incompatible.missing_keys)} tensors"
            )
        if model_variant in {"dcfr", "dcfr_v2", "dcfr_v3"}:
            self._configure_dcfr_trainability()
        elif model_variant.startswith("cart_"):
            self._configure_cart_trainability()

    def _configure_cart_trainability(self) -> None:
        if hasattr(self.net, "configure_residual_trainability"):
            self.net.configure_residual_trainability()
            return
        scope = resolve_cart_backbone_scope(
            self.hparams.cart_backbone_scope, self.hparams.freeze_backbone,
        )
        for name, parameter in self.net.named_parameters():
            parameter.requires_grad_(
                cart_backbone_trainable(name, scope)
                or self.net.is_adapter_parameter(name)
                or name.startswith(tuple(
                    f"fre{level}.frequency_refine.experts." for level in (1, 2, 3)
                ))
                or (
                    self.hparams.cart_train_scope == "frequency"
                    and self.net.is_frequency_parameter(name)
                )
            )
            if (hasattr(self.net, "is_permanently_frozen_parameter")
                    and self.net.is_permanently_frozen_parameter(name)):
                parameter.requires_grad_(False)

    def _configure_dcfr_trainability(self) -> None:
        for name, parameter in self.net.named_parameters():
            trainable = self.net.is_adapter_parameter(name)
            if not self.hparams.freeze_backbone:
                if self.hparams.backbone_train_scope == "all":
                    trainable = True
                elif self.hparams.backbone_train_scope == "decoder":
                    trainable = trainable or (
                        self.hparams.model_variant in {"dcfr_v2", "dcfr_v3"}
                        and self.net.is_decoder_parameter(name)
                    )
            parameter.requires_grad_(trainable)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)

    def _reference_prediction(self, image: torch.Tensor) -> torch.Tensor | None:
        reference_net = self._reference_net
        if reference_net is None:
            return None
        reference_parameter = next(reference_net.parameters())
        if reference_parameter.device != image.device:
            reference_net.to(image.device)
        reference_net.eval()
        with torch.no_grad():
            return reference_net(image)

    def _crur_stage(self) -> str:
        if self.current_epoch < self.hparams.specialist_epochs:
            return "specialists"
        if self.current_epoch < (
            self.hparams.specialist_epochs + self.hparams.router_epochs
        ):
            return "router"
        return "joint"

    def _utility_temperature(self) -> float:
        start = self.hparams.utility_temperature
        end = self.hparams.utility_temperature_end
        first_joint_epoch = self.hparams.specialist_epochs
        denominator = max(self.hparams.max_epochs - first_joint_epoch - 1, 1)
        progress = min(
            max((self.current_epoch - first_joint_epoch) / denominator, 0.0),
            1.0,
        )
        return float(start * ((end / start) ** progress))

    def on_train_epoch_start(self) -> None:
        if self.hparams.model_variant.startswith("cart_"):
            self._configure_cart_trainability()
            if hasattr(self.net, "set_router_temperature"):
                progress = min(self.current_epoch / max(self.hparams.max_epochs - 1, 1), 1.0)
                start, end = (
                    self.hparams.cart_router_temperature,
                    self.hparams.cart_router_temperature_end,
                )
                self.net.set_router_temperature(start * ((end / start) ** progress))
            if hasattr(self.net, "set_routing_progress"):
                self.net.set_routing_progress(
                    self.current_epoch, self.hparams.cart_dense_epochs,
                    self.hparams.cart_router_noise_scale, self.hparams.cart_noise_anneal_epochs,
                )
            backbone_state = resolve_cart_backbone_scope(
                self.hparams.cart_backbone_scope, self.hparams.freeze_backbone,
            )
            print(
                f"{self.hparams.model_variant.upper()} training "
                f"(epoch {self.current_epoch}, AdaIR backbone={backbone_state}, "
                f"CART scope={self.hparams.cart_train_scope})"
            )
            return
        if self.hparams.model_variant in {"dcfr", "dcfr_v2", "dcfr_v3"}:
            self._configure_dcfr_trainability()
            backbone_state = "frozen" if self.hparams.freeze_backbone else self.hparams.backbone_train_scope
            print(
                f"{self.hparams.model_variant.upper()} training (epoch {self.current_epoch}, "
                f"official backbone={backbone_state})"
            )
            return
        if self.hparams.model_variant not in {
            "crur_v2",
            "crur_v3",
            "crur_v4",
            "crur_v5",
            "crur_v6",
        }:
            return

        stage = self._crur_stage()
        for parameter in self.net.parameters():
            parameter.requires_grad_(False)
        if stage == "specialists":
            for parameter in self.net.utility_router.experts.parameters():
                parameter.requires_grad_(True)
            self.net.utility_router.expert_scale.requires_grad_(True)
        elif stage == "router":
            local_router = (
                self.net.utility_router.local_gate_router
                if self.hparams.model_variant == "crur_v6"
                else self.net.utility_router.router
            )
            for parameter in local_router.parameters():
                parameter.requires_grad_(True)
            if self.hparams.model_variant in {"crur_v5", "crur_v6"}:
                for parameter in self.net.utility_router.global_router.parameters():
                    parameter.requires_grad_(True)
            elif self.hparams.model_variant in {"crur_v3", "crur_v4"}:
                self.net.utility_router.expert_gates.requires_grad_(True)
            else:
                self.net.utility_router.residual_scale.requires_grad_(True)
        else:
            for parameter in self.net.utility_router.parameters():
                parameter.requires_grad_(True)
            if (
                self.hparams.model_variant in {"crur_v5", "crur_v6"}
                and self.hparams.v5_focus_weak_experts
            ):
                for parameter in self.net.utility_router.global_router.parameters():
                    parameter.requires_grad_(False)
                for expert_index in (3, 5):
                    for parameter in self.net.utility_router.experts[
                        expert_index
                    ].parameters():
                        parameter.requires_grad_(False)
                self.net.utility_router.expert_scale.requires_grad_(False)
            if not self.hparams.freeze_backbone:
                for parameter in self.net.parameters():
                    parameter.requires_grad_(True)
        backbone_state = "frozen" if self.hparams.freeze_backbone else "trainable"
        print(
            f"{self.hparams.model_variant.upper()} training stage: {stage} "
            f"(epoch {self.current_epoch}, joint backbone={backbone_state})"
        )

    def training_step(self, batch, batch_idx):
        (metadata, degraded, clean) = batch
        task_ids = metadata[1].to(device=degraded.device, dtype=torch.long)
        if self.hparams.model_variant.startswith("cart_residual_"):
            # step counts minibatches, not accumulated optimizer updates. This
            # keeps cyclic exposure identical across resumed accumulation runs.
            batches = self.trainer.num_training_batches
            step = int(self.current_epoch * batches + batch_idx)
            loss_function = residual_training_loss_v2 if hasattr(self.net, "factor_weights") else residual_training_loss
            extra = {"expert_aux_weight": self.hparams.cart_residual_expert_aux_weight} if hasattr(self.net, "factor_weights") else {}
            loss, metrics = loss_function(
                self.net, degraded, clean, epoch=self.current_epoch, step=step,
                warmup_epochs=self.hparams.cart_residual_warmup_epochs,
                specialize_epochs=self.hparams.cart_residual_specialize_epochs,
                router_weight=self.hparams.cart_residual_router_weight,
                **extra,
            )
            self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=degraded.shape[0])
            self.log("train_loss", loss, on_step=True, on_epoch=True,
                     prog_bar=True, batch_size=degraded.shape[0])
            return loss
        if self.hparams.model_variant.startswith("cart_"):
            family_mapping = torch.tensor((0, 0, 0, 1, 2, 3, 4), device=task_ids.device)
            family_targets = family_mapping[task_ids]
            restored = self.net(degraded)
            reconstruction_loss = self.loss_fn(restored, clean)
            task_loss = reconstruction_loss.new_zeros(())
            task_accuracy = reconstruction_loss.new_zeros(())
            if self.net.task_classifier is not None:
                if self.net.latest_task_logits is None:
                    raise RuntimeError("CART task feature was not evaluated")
                task_loss = torch.nn.functional.cross_entropy(
                    self.net.latest_task_logits, family_targets
                )
                task_accuracy = (
                    self.net.latest_task_logits.argmax(dim=1) == family_targets
                ).float().mean()
            balance_loss = reconstruction_loss.new_zeros(())
            if hasattr(self.net, "router_balance_loss"):
                balance_loss = self.net.router_balance_loss()
            weighted_balance_loss = (
                self.hparams.cart_balance_weight * balance_loss
                if self.hparams.cart_balance_weight > 0
                else reconstruction_loss.new_zeros(())
            )
            loss = (
                reconstruction_loss + self.hparams.cart_task_weight * task_loss
                + weighted_balance_loss
            )
            cart_metrics = {
                **self.net.adapter_diagnostics(),
                "cart_reconstruction_loss": reconstruction_loss,
            }
            if self.net.task_classifier is not None:
                cart_metrics.update({
                    "cart_task_loss": task_loss,
                    "cart_task_accuracy": task_accuracy,
                })
            if hasattr(self.net, "router_balance_loss"):
                cart_metrics["cart_expert_balance_loss"] = balance_loss
                cart_metrics["cart_expert_weighted_balance_loss"] = weighted_balance_loss.detach()
                cart_metrics["cart_expert_balance_weight"] = reconstruction_loss.new_tensor(
                    self.hparams.cart_balance_weight
                )
            self.log_dict(
                cart_metrics,
                on_step=False,
                on_epoch=True,
                batch_size=degraded.shape[0],
            )
            if hasattr(self.net, "routing_diagnostics"):
                for name, (value, count) in self.net.routing_diagnostics(family_targets).items():
                    self.log(name, value, on_step=False, on_epoch=True, batch_size=count)
        elif self.hparams.model_variant in {"dcfr_v2", "dcfr_v3"}:
            family_mapping = torch.tensor(
                (0, 0, 0, 1, 2, 3, 4), device=task_ids.device
            )
            family_targets = family_mapping[task_ids]
            teacher_epochs = self.hparams.route_teacher_epochs
            teacher_forcing = (
                max(0.0, 1.0 - self.current_epoch / teacher_epochs)
                if teacher_epochs > 0
                else 0.0
            )
            fixed_base = self._reference_prediction(degraded)
            if fixed_base is None:
                routed = self.net.forward_with_base(
                    degraded,
                    family_targets=family_targets,
                    teacher_forcing=teacher_forcing,
                )
                restored = routed.restored
                base_restored = routed.base_restored
            else:
                restored = self.net(
                    degraded,
                    family_targets=family_targets,
                    teacher_forcing=teacher_forcing,
                )
                base_restored = fixed_base
            reconstruction_loss = self.loss_fn(restored, clean)
            restored_per_sample = (restored - clean).abs().mean(dim=(1, 2, 3))
            base_per_sample = (base_restored - clean).abs().mean(
                dim=(1, 2, 3)
            )
            regression_loss = torch.relu(
                restored_per_sample - base_per_sample.detach()
            ).mean()
            residual_loss = (restored - base_restored.detach()).abs().mean()
            if self.net.latest_family_logits is None:
                raise RuntimeError("DCFR-v2 degradation prior was not evaluated")
            family_loss = torch.nn.functional.cross_entropy(
                self.net.latest_family_logits, family_targets
            )
            family_accuracy = (
                self.net.latest_family_logits.argmax(dim=1) == family_targets
            ).float().mean()
            local_loss = reconstruction_loss.new_zeros(())
            local_losses = {}
            if self.hparams.model_variant == "dcfr_v3":
                local_logits = self.net.latest_local_logits
                local_route = self.net.latest_local_route
                if local_logits is None or local_route is None:
                    raise RuntimeError("DCFR-v3 local router was not evaluated")
                local_targets = family_targets[:, None, None].expand(
                    -1, local_logits.shape[-2], local_logits.shape[-1]
                )
                local_ce = torch.nn.functional.cross_entropy(local_logits, local_targets)
                local_tv = (
                    (local_route[:, :, 1:, :] - local_route[:, :, :-1, :]).abs().mean()
                    + (local_route[:, :, :, 1:] - local_route[:, :, :, :-1]).abs().mean()
                )
                local_consistency = (
                    local_route.mean(dim=(2, 3)) - self.net.latest_global_route
                ).abs().mean()
                local_loss = (
                    self.hparams.dcfr_local_route_weight * local_ce
                    + self.hparams.dcfr_local_tv_weight * local_tv
                    + self.hparams.dcfr_local_consistency_weight * local_consistency
                )
                local_losses = {
                    "dcfr_local_route_loss": local_ce,
                    "dcfr_local_tv_loss": local_tv,
                    "dcfr_local_consistency_loss": local_consistency,
                }
            loss = (
                reconstruction_loss
                + self.hparams.utility_global_route_weight * family_loss
                + self.hparams.adapter_regression_weight * regression_loss
                + local_loss
                + self.hparams.adapter_residual_weight * residual_loss
            )
            self.log_dict(
                {
                    **self.net.adapter_diagnostics(),
                    "dcfr_family_loss": family_loss,
                    "dcfr_family_accuracy": family_accuracy,
                    "dcfr_teacher_forcing": teacher_forcing,
                    "dcfr_regression_loss": regression_loss,
                    **local_losses,
                    "dcfr_residual_loss": residual_loss,
                },
                on_step=False,
                on_epoch=True,
                batch_size=degraded.shape[0],
            )
        elif hasattr(self.net, "forward_with_aux"):
            routed = self.net.forward_with_aux(degraded)
            restored = routed.restored
            reconstruction_loss = self.loss_fn(restored, clean)
            base_l1 = self.loss_fn(routed.base_restored, clean)
            if self.hparams.model_variant in {
                "crur_v2",
                "crur_v3",
                "crur_v4",
                "crur_v5",
                "crur_v6",
            }:
                temperature = self._utility_temperature()
                global_route = None
                if self.hparams.model_variant == "crur_v6":
                    utility = family_masked_utility_losses(
                        routed.candidate_restorations,
                        clean,
                        routed.global_route_probabilities,
                        routed.local_gate_probabilities,
                        task_ids,
                        window_size=self.hparams.utility_window_size,
                        minimum_gain=self.hparams.utility_minimum_gain,
                        confidence_scale=self.hparams.utility_confidence_scale,
                    )
                    specialist = task_specialized_residual_losses(
                        routed.candidate_restorations,
                        routed.base_restored,
                        degraded,
                        clean,
                        task_ids,
                        weak_expert_boost=self.hparams.v5_weak_expert_boost,
                        rain_mask_threshold=self.hparams.rain_mask_threshold,
                        rain_mask_dilation=self.hparams.rain_mask_dilation,
                    )
                    global_route = global_degradation_routing_loss_v6(
                        routed.global_route_probabilities,
                        task_ids,
                    )
                elif self.hparams.model_variant == "crur_v5":
                    utility = benefit_aware_utility_losses(
                        routed.candidate_restorations,
                        clean,
                        routed.route_probabilities,
                        temperature=temperature,
                        window_size=self.hparams.utility_window_size,
                        minimum_gain=self.hparams.utility_minimum_gain,
                        confidence_scale=self.hparams.utility_confidence_scale,
                    )
                    specialist = task_separated_specialist_losses(
                        routed.candidate_restorations,
                        degraded,
                        clean,
                        task_ids,
                        weak_expert_boost=self.hparams.v5_weak_expert_boost,
                    )
                    global_route = global_degradation_routing_loss(
                        routed.global_route_probabilities,
                        task_ids,
                    )
                elif self.hparams.model_variant in {"crur_v3", "crur_v4"}:
                    utility = benefit_aware_utility_losses(
                        routed.candidate_restorations,
                        clean,
                        routed.route_probabilities,
                        temperature=temperature,
                        window_size=self.hparams.utility_window_size,
                        minimum_gain=self.hparams.utility_minimum_gain,
                        confidence_scale=self.hparams.utility_confidence_scale,
                    )
                    specialist = task_specialist_losses(
                        routed.candidate_restorations,
                        clean,
                        task_ids,
                    )
                else:
                    utility = confidence_aware_utility_losses(
                        routed.candidate_restorations,
                        clean,
                        routed.route_probabilities,
                        temperature=temperature,
                        window_size=self.hparams.utility_window_size,
                    )
                    specialist = specialist_losses(
                        routed.candidate_restorations, clean
                    )

                stage = self._crur_stage()
                if stage == "specialists":
                    reconstruction_loss = base_l1
                    loss = (
                        specialist["specialist"]
                        + self.hparams.utility_diversity_weight
                        * specialist["diversity"]
                    )
                    if self.hparams.model_variant in {"crur_v5", "crur_v6"}:
                        loss = (
                            loss
                            + self.hparams.utility_leakage_weight
                            * specialist["leakage"]
                        )
                elif stage == "router":
                    loss = (
                        reconstruction_loss
                        + self.hparams.utility_route_weight * utility["route"]
                        + self.hparams.utility_balance_weight * utility["balance"]
                    )
                    if global_route is not None:
                        loss = (
                            loss
                            + self.hparams.utility_global_route_weight
                            * global_route["loss"]
                        )
                else:
                    loss = (
                        reconstruction_loss
                        + self.hparams.utility_route_weight * utility["route"]
                        + self.hparams.utility_expert_weight * utility["expert"]
                        + self.hparams.utility_balance_weight * utility["balance"]
                        + self.hparams.utility_specialist_weight
                        * specialist["specialist"]
                        + self.hparams.utility_diversity_weight
                        * specialist["diversity"]
                    )
                    if global_route is not None:
                        loss = (
                            loss
                            + self.hparams.utility_global_route_weight
                            * global_route["loss"]
                            + self.hparams.utility_leakage_weight
                            * specialist["leakage"]
                        )

                specialist_logs = {
                    "utility_temperature": temperature,
                    "utility_confidence": utility["confidence"],
                    "utility_specialist_loss": specialist["specialist"],
                    "utility_diversity_loss": specialist["diversity"],
                    "utility_useful_fraction": utility.get(
                        "useful_fraction",
                        torch.zeros((), device=degraded.device),
                    ),
                }
                if self.hparams.model_variant in {"crur_v5", "crur_v6"}:
                    specialist_logs.update(
                        {
                            "utility_task_leakage": specialist["leakage"],
                            **{
                                f"utility_{name}_loss": specialist[name]
                                for name in V5_EXPERT_NAMES[1:]
                            },
                        }
                    )
                    if self.hparams.model_variant == "crur_v6":
                        for metric_name, metric_values in (
                            ("candidate_delta_psnr", utility["task_delta_psnr"]),
                            ("useful_fraction", utility["task_useful_fraction"]),
                            ("gate_accuracy", utility["task_gate_accuracy"]),
                            ("oracle_gain", utility["task_oracle_gain"]),
                            ("gate_load", utility["task_gate_load"]),
                        ):
                            specialist_logs.update(
                                {
                                    f"utility_{metric_name}_{task_name}": value
                                    for task_name, value in metric_values.items()
                                }
                            )
                else:
                    specialist_logs.update(
                        {
                            "utility_detail_loss": specialist["detail"],
                            "utility_directional_loss": specialist["directional"],
                            "utility_photometric_loss": specialist["photometric"],
                        }
                    )
                if global_route is not None:
                    global_expert_names = (
                        V6_GLOBAL_EXPERT_NAMES
                        if self.hparams.model_variant == "crur_v6"
                        else V5_GLOBAL_EXPERT_NAMES
                    )
                    specialist_logs.update(
                        {
                            "utility_global_route_loss": global_route["loss"],
                            "utility_global_route_accuracy": global_route["accuracy"],
                            **{
                                f"utility_global_load_{name}": global_route["load"][index]
                                for index, name in enumerate(global_expert_names)
                            },
                            **{
                                f"utility_global_target_load_{name}": global_route[
                                    "target_load"
                                ][index]
                                for index, name in enumerate(global_expert_names)
                            },
                        }
                    )
                self.log_dict(
                    specialist_logs,
                    on_step=False,
                    on_epoch=True,
                    batch_size=degraded.shape[0],
                )
            else:
                utility = counterfactual_utility_losses(
                    routed.candidate_restorations,
                    clean,
                    routed.route_probabilities,
                    temperature=self.hparams.utility_temperature,
                    window_size=self.hparams.utility_window_size,
                )
                loss = (
                    reconstruction_loss
                    + self.hparams.utility_route_weight * utility["route"]
                    + self.hparams.utility_expert_weight * utility["expert"]
                    + self.hparams.utility_balance_weight * utility["balance"]
                )
            self.log_dict(
                {
                    "train_objective": loss,
                    "utility_route_loss": utility["route"],
                    "utility_expert_loss": utility["expert"],
                    "utility_balance_loss": utility["balance"],
                    "utility_route_accuracy": utility["accuracy"],
                    "utility_route_entropy": utility["route_entropy"],
                    "utility_oracle_entropy": utility["oracle_entropy"],
                    "utility_oracle_l1": utility["oracle_l1"],
                    "utility_oracle_gain": utility.get(
                        "oracle_gain",
                        (base_l1 - utility["oracle_l1"]).detach(),
                    ),
                },
                on_step=False,
                on_epoch=True,
                batch_size=degraded.shape[0],
            )
            if self.hparams.model_variant == "crur_v6":
                expert_names = V6_EXPERT_NAMES
            elif self.hparams.model_variant == "crur_v5":
                expert_names = V5_EXPERT_NAMES
            else:
                expert_names = ("identity", "detail", "directional", "photometric")
            self.log_dict(
                {
                    **{
                        f"utility_route_load_{name}": utility["route_load"][index]
                        for index, name in enumerate(expert_names)
                    },
                    **{
                        f"utility_oracle_load_{name}": utility["oracle_load"][index]
                        for index, name in enumerate(expert_names)
                    },
                },
                on_step=False,
                on_epoch=True,
                batch_size=degraded.shape[0],
            )
            if self.hparams.model_variant in {"crur_v3", "crur_v4"}:
                gates = self.net.utility_router.expert_gates.tanh()
                self.log_dict(
                    {
                        f"utility_gate_{name}": gates[index].mean()
                        for index, name in enumerate(expert_names)
                    },
                    on_step=False,
                    on_epoch=True,
                    batch_size=degraded.shape[0],
                )
        else:
            restored = self.net(degraded)
            reconstruction_loss = self.loss_fn(restored, clean)
            loss = reconstruction_loss
            if self.hparams.model_variant == "dcfr":
                if self.net.latest_family_logits is None:
                    raise RuntimeError("DCFR degradation prior was not evaluated")
                family_mapping = torch.tensor(
                    (0, 0, 0, 1, 2, 3, 4), device=task_ids.device
                )
                family_targets = family_mapping[task_ids]
                family_loss = torch.nn.functional.cross_entropy(
                    self.net.latest_family_logits, family_targets
                )
                family_accuracy = (
                    self.net.latest_family_logits.argmax(dim=1) == family_targets
                ).float().mean()
                loss = (
                    loss
                    + self.hparams.utility_global_route_weight * family_loss
                )
                self.log_dict(
                    {
                        **self.net.adapter_diagnostics(),
                        "dcfr_family_loss": family_loss,
                        "dcfr_family_accuracy": family_accuracy,
                    },
                    on_step=False,
                    on_epoch=True,
                    batch_size=degraded.shape[0],
                )

        per_sample_l1 = (restored - clean).abs().mean(dim=(1, 2, 3))
        for task_id, task_name in TASK_NAMES.items():
            task_mask = task_ids == task_id
            if task_mask.any():
                self.log(
                    f"train_l1_{task_name}",
                    per_sample_l1[task_mask].mean(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=int(task_mask.sum().item()),
                )

        rain_samples = task_ids == 3
        if rain_samples.any():
            rain_restored = restored[rain_samples]
            rain_degraded = degraded[rain_samples]
            rain_clean = clean[rain_samples]
            rain_difference = (rain_degraded - rain_clean).abs().amax(
                dim=1, keepdim=True
            )
            rain_mask = (
                rain_difference > self.hparams.rain_mask_threshold
            ).to(rain_restored.dtype)
            dilation = self.hparams.rain_mask_dilation
            if dilation > 1:
                rain_mask = torch.nn.functional.max_pool2d(
                    rain_mask,
                    kernel_size=dilation,
                    stride=1,
                    padding=dilation // 2,
                )
            region_error = (rain_restored - rain_clean).abs() * rain_mask
            region_denominator = rain_mask.sum() * rain_restored.shape[1]
            rain_region_loss = region_error.sum() / region_denominator.clamp_min(1.0)

            restored_dx = rain_restored[..., :, 1:] - rain_restored[..., :, :-1]
            clean_dx = rain_clean[..., :, 1:] - rain_clean[..., :, :-1]
            restored_dy = rain_restored[..., 1:, :] - rain_restored[..., :-1, :]
            clean_dy = rain_clean[..., 1:, :] - rain_clean[..., :-1, :]
            rain_gradient_loss = (
                (restored_dx - clean_dx).abs().mean()
                + (restored_dy - clean_dy).abs().mean()
            )
            # V6 already applies rain-region supervision directly to the
            # derain candidate during specialist training. Apply the routed
            # output auxiliary only in the joint stage so unrelated experts
            # cannot receive rain gradients through an untrained mixture.
            apply_rain_auxiliary = (
                self.hparams.model_variant != "crur_v6"
                or self._crur_stage() == "joint"
            )
            if apply_rain_auxiliary:
                loss = (
                    loss
                    + self.hparams.rain_region_loss_weight * rain_region_loss
                    + self.hparams.rain_gradient_loss_weight * rain_gradient_loss
                )
            self.log_dict(
                {
                    "rain_region_loss": rain_region_loss,
                    "rain_gradient_loss": rain_gradient_loss,
                    "rain_changed_fraction": rain_mask.mean(),
                },
                on_step=False,
                on_epoch=True,
                batch_size=int(rain_samples.sum().item()),
            )
        self.log(
            "train_loss",
            reconstruction_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=degraded.shape[0],
        )
        return loss

    def on_validation_epoch_start(self) -> None:
        self._validation_stats = {
            task_id: {
                "count": 0,
                "psnr": 0.0,
                "base_psnr": 0.0,
                "ssim": 0.0,
                "base_ssim": 0.0,
            }
            for task_id in TASK_NAMES
        }

    def validation_step(self, batch, batch_idx):
        del batch_idx
        metadata, degraded, clean = batch
        task_ids = metadata[1].to(device=degraded.device, dtype=torch.long)
        fixed_base = self._reference_prediction(degraded)
        if hasattr(self.net, "validation_counterfactuals"):
            restored, carrier, forced, diagnostics = self.net.validation_counterfactuals(degraded, clean)
            self.log_dict({key: value.mean() for key, value in diagnostics.items()},
                          on_step=False, on_epoch=True, batch_size=degraded.shape[0])
            # Family/task-specific diagnostics avoid hiding failures behind the
            # different crop counts; these never replace the native val score.
            for task_id, task_name in TASK_NAMES.items():
                mask = task_ids == task_id
                if mask.any():
                    count = int(mask.sum())
                    for key in ("val_residual_current_minus_carrier", "val_residual_forced_top2_minus_carrier",
                                "val_residual_best_single_minus_carrier", "val_residual_bypass_fraction"):
                        self.log(f"{key}_{task_name}", diagnostics[key][mask].mean(),
                                 on_step=False, on_epoch=True, batch_size=count)
            base_restored = fixed_base if fixed_base is not None else carrier
        elif (
            self.hparams.model_variant in {"dcfr_v2", "dcfr_v3"}
            or self.hparams.model_variant.startswith("cart_")
        ) and fixed_base is not None:
            restored = self.net(degraded)
            base_restored = fixed_base
        elif hasattr(self.net, "forward_with_base"):
            routed = self.net.forward_with_base(degraded)
            restored = routed.restored
            base_restored = routed.base_restored
        elif hasattr(self.net, "forward_with_aux"):
            routed = self.net.forward_with_aux(degraded)
            restored = routed.restored
            base_restored = routed.base_restored
        else:
            restored = self.net(degraded)
            base_restored = restored

        if self.hparams.model_variant.startswith("cart_ablation_"):
            # This L1-only study has no classifier; log routing independently.
            diagnostics = self.net.adapter_diagnostics()
            if diagnostics:
                self.log_dict({f"val_{key}": value for key, value in diagnostics.items()},
                              on_step=False, on_epoch=True, batch_size=degraded.shape[0])

        if (
            self.hparams.model_variant.startswith("cart_")
            and self.net.latest_task_logits is not None
        ):
            family_mapping = torch.tensor(
                (0, 0, 0, 1, 2, 3, 4), device=task_ids.device
            )
            family_targets = family_mapping[task_ids]
            self.log(
                "val_cart_task_accuracy",
                (self.net.latest_task_logits.argmax(dim=1) == family_targets)
                .float()
                .mean(),
                on_step=False,
                on_epoch=True,
                batch_size=degraded.shape[0],
            )
            self.log(
                "val_cart_task_loss",
                torch.nn.functional.cross_entropy(
                    self.net.latest_task_logits, family_targets
                ),
                on_step=False,
                on_epoch=True,
                batch_size=degraded.shape[0],
            )
            if hasattr(self.net, "routing_diagnostics"):
                for name, (value, count) in self.net.routing_diagnostics(
                    family_targets, prefix="val_cart"
                ).items():
                    self.log(name, value, on_step=False, on_epoch=True, batch_size=count)
                self.log_dict(
                    {f"val_{key}": value for key, value in self.net.adapter_diagnostics().items()
                     if key.startswith(("cart_expert_", "cart_router_", "cart_residual_"))},
                    on_step=False, on_epoch=True, batch_size=degraded.shape[0],
                )

        restored = restored.float().clamp(0, 1)
        base_restored = base_restored.float().clamp(0, 1)
        clean = clean.float()
        restored_mse = (restored - clean).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        base_mse = (base_restored - clean).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        restored_psnr = -10.0 * torch.log10(restored_mse)
        base_psnr = -10.0 * torch.log10(base_mse)
        restored_ssim = batch_ssim(restored, clean)
        base_ssim = batch_ssim(base_restored, clean)

        for task_id in TASK_NAMES:
            mask = task_ids == task_id
            if not mask.any():
                continue
            count = int(mask.sum().item())
            statistics = self._validation_stats[task_id]
            statistics["count"] += count
            statistics["psnr"] += float(restored_psnr[mask].sum().item())
            statistics["base_psnr"] += float(base_psnr[mask].sum().item())
            statistics["ssim"] += float(restored_ssim[mask].sum().item())
            statistics["base_ssim"] += float(base_ssim[mask].sum().item())

    def on_validation_epoch_end(self) -> None:
        task_deltas = {}
        task_ssim_deltas = {}
        for task_id, task_name in TASK_NAMES.items():
            statistics = self._validation_stats[task_id]
            count = statistics["count"]
            if not count:
                continue
            psnr = statistics["psnr"] / count
            base_psnr = statistics["base_psnr"] / count
            ssim = statistics["ssim"] / count
            base_ssim = statistics["base_ssim"] / count
            delta_psnr = psnr - base_psnr
            delta_ssim = ssim - base_ssim
            task_deltas[task_id] = delta_psnr
            task_ssim_deltas[task_id] = delta_ssim
            self.log(f"val_psnr_{task_name}", psnr, on_epoch=True)
            self.log(f"val_ssim_{task_name}", ssim, on_epoch=True)
            self.log(f"val_delta_psnr_{task_name}", delta_psnr, on_epoch=True)
            self.log(f"val_delta_ssim_{task_name}", delta_ssim, on_epoch=True)

        family_tasks = {
            "denoise": (0, 1, 2),
            "derain": (3,),
            "dehaze": (4,),
            "deblur": (5,),
            "enhance": (6,),
        }
        family_deltas = {}
        family_ssim_deltas = {}
        for family, task_group in family_tasks.items():
            available = [task_deltas[task] for task in task_group if task in task_deltas]
            available_ssim = [
                task_ssim_deltas[task]
                for task in task_group
                if task in task_ssim_deltas
            ]
            if not available:
                continue
            family_deltas[family] = sum(available) / len(available)
            family_ssim_deltas[family] = sum(available_ssim) / len(available_ssim)
            self.log(
                f"val_delta_psnr_{family}",
                family_deltas[family],
                on_epoch=True,
            )
            self.log(
                f"val_delta_ssim_{family}",
                family_ssim_deltas[family],
                on_epoch=True,
            )

        if family_deltas:
            deltas = torch.tensor(
                list(family_deltas.values()), device=self.device, dtype=torch.float32
            )
            macro_delta = deltas.mean()
            regression_penalty = (-deltas).clamp_min(0).mean()
            score = (
                macro_delta
                - self.hparams.validation_regression_penalty * regression_penalty
            )
            self.log("val_macro_delta_psnr", macro_delta, prog_bar=True)
            self.log("val_regression_penalty", regression_penalty)
            self.log("val_score", score, prog_bar=True)

        if family_ssim_deltas:
            self.log(
                "val_macro_delta_ssim",
                sum(family_ssim_deltas.values()) / len(family_ssim_deltas),
            )

    def configure_optimizers(self):
        if self.hparams.model_variant.startswith("cart_") and self.hparams.cart_backbone_learning_rate is not None:
            # Keep group membership identical between frozen/decoder runs, so
            # their only difference is trainability, not frequency/router LRs.
            shared, adapters, backbone = [], [], []
            for name, parameter in self.net.named_parameters():
                if self.net.is_adapter_parameter(name):
                    adapters.append(parameter)
                elif is_cart_main_backbone_parameter(name):
                    backbone.append(parameter)
                else:
                    shared.append(parameter)
            adapter_lr = self.hparams.new_module_learning_rate
            optimizer = optim.AdamW([
                {"params": shared, "lr": self.hparams.learning_rate, "name": "frequency_shared"},
                {"params": adapters, "lr": adapter_lr if adapter_lr is not None else self.hparams.learning_rate,
                 "name": "new_modules"},
                {"params": backbone, "lr": self.hparams.cart_backbone_learning_rate, "name": "main_backbone"},
            ])
        elif (
            (
                self.hparams.model_variant in {"dcfr", "dcfr_v2", "dcfr_v3"}
                or self.hparams.model_variant.startswith("cart_")
            )
            and self.hparams.new_module_learning_rate is not None
        ):
            backbone_parameters = []
            new_parameters = []
            for name, parameter in self.net.named_parameters():
                target = (
                    new_parameters
                    if self.net.is_adapter_parameter(name)
                    else backbone_parameters
                )
                target.append(parameter)
            optimizer = optim.AdamW(
                [
                    {
                        "params": backbone_parameters,
                        "lr": self.hparams.learning_rate,
                    },
                    {
                        "params": new_parameters,
                        "lr": self.hparams.new_module_learning_rate,
                    },
                ]
            )
        elif (
            self.hparams.model_variant
            in {"crur", "crur_v2", "crur_v3", "crur_v4", "crur_v5", "crur_v6"}
            and self.hparams.new_module_learning_rate is not None
        ):
            backbone_parameters = []
            new_parameters = []
            for name, parameter in self.net.named_parameters():
                if name.startswith("utility_router."):
                    new_parameters.append(parameter)
                else:
                    backbone_parameters.append(parameter)
            optimizer = optim.AdamW(
                [
                    {
                        "params": backbone_parameters,
                        "lr": self.hparams.learning_rate,
                    },
                    {
                        "params": new_parameters,
                        "lr": self.hparams.new_module_learning_rate,
                    },
                ]
            )
        else:
            optimizer = optim.AdamW(
                self.parameters(), lr=self.hparams.learning_rate
            )
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer,
            warmup_epochs=self.hparams.warmup_epochs,
            max_epochs=self.hparams.max_epochs,
            warmup_start_lr=self.hparams.warmup_start_lr,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-variant",
        choices=sorted(MODEL_MODULES),
        default="original",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument(
        "--warmup-start-lr",
        type=float,
        default=0.0,
        help="Initial scheduler learning rate (default: 0 for legacy experiments).",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--new-module-lr",
        type=float,
        default=None,
        help=(
            "Optional learning rate for CRUR router/expert parameters; the "
            "base --lr is retained for the pretrained AdaIR backbone."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulate-grad-batches", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=1024,
        help="Number of profiled samples drawn per epoch; 0 uses the dataset-derived size.",
    )
    parser.add_argument(
        "--sampling-strategy",
        choices=(
            "original_profile",
            "rain_focused",
            "uniform_restoration",
            "weak_restoration",
            "sqrt_balanced",
            "uniform_task",
        ),
        default="original_profile",
        help=(
            "Task sampling profile. original_profile preserves the complete AdaIR "
            "dataset/repetition mix after dataset reduction; uniform_restoration "
            "assigns 20%% to each restoration family and splits denoising among sigmas."
        ),
    )
    parser.add_argument(
        "--de-type",
        nargs="+",
        default=[
            "denoise_15", "denoise_25", "denoise_50", "derain",
            "dehaze", "deblur", "enhance",
        ],
    )

    parser.add_argument("--data-file-dir", default="data_reduced/lists/")
    parser.add_argument("--denoise-dir", default="data_reduced/Train/Denoise/")
    parser.add_argument("--derain-dir", default="data_reduced/Train/Derain/")
    parser.add_argument("--dehaze-dir", default="data_reduced/Train/Dehaze/")
    parser.add_argument("--gopro-dir", default="data_reduced/Train/Deblur/")
    parser.add_argument("--enhance-dir", default="data_reduced/Train/Enhance/")
    parser.add_argument(
        "--rain-crop-candidates",
        type=int,
        default=1,
        help="Choose the strongest-rain crop among this many random candidates.",
    )
    parser.add_argument("--rain-region-loss-weight", type=float, default=0.0)
    parser.add_argument("--rain-gradient-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--rain-mask-threshold",
        type=float,
        default=5.0 / 255.0,
        help="RGB residual threshold used to identify rain-affected pixels.",
    )
    parser.add_argument(
        "--rain-mask-dilation",
        type=int,
        default=3,
        help="Odd dilation kernel for the supervised rain-region mask.",
    )

    parser.add_argument("--checkpoint-root", type=Path, default=Path("experiment_checkpoints"))
    parser.add_argument("--log-dir", type=Path, default=Path("experiment_logs"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--logger", choices=("csv", "wandb", "none"), default="csv")
    parser.add_argument("--wandb-project", default="AdaIR-ablation")
    parser.add_argument("--accelerator", choices=("auto", "gpu", "cpu"), default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument(
        "--precision",
        choices=("32-true", "16-mixed", "bf16-mixed"),
        default="16-mixed",
    )
    parser.add_argument(
        "--deterministic",
        choices=("warn", "strict", "off"),
        default="off",
        help="'warn' preserves reproducibility where CUDA kernels support it without aborting.",
    )
    parser.add_argument("--checkpoint-policy", choices=("compact", "legacy"), default="compact",
                        help="compact: only validation macro best + rolling last; legacy: task bests and milestones too.")
    parser.add_argument("--checkpoint-every", type=int, default=5,
                        help="Milestone interval under --checkpoint-policy legacy; ignored by compact.")
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.0,
        help=(
            "Scene-grouped fraction held out from the reduced training set; "
            "zero preserves legacy training behavior."
        ),
    )
    parser.add_argument("--validation-batch-size", type=int, default=2)
    parser.add_argument("--check-val-every-n-epoch", type=int, default=1)
    parser.add_argument(
        "--validation-regression-penalty",
        type=float,
        default=1.0,
        help="Penalty on negative per-family validation PSNR deltas.",
    )
    parser.add_argument("--utility-route-weight", type=float, default=0.01)
    parser.add_argument("--utility-expert-weight", type=float, default=0.05)
    parser.add_argument("--utility-balance-weight", type=float, default=0.001)
    parser.add_argument("--utility-temperature", type=float, default=0.01)
    parser.add_argument("--utility-temperature-end", type=float, default=0.002)
    parser.add_argument("--utility-window-size", type=int, default=7)
    parser.add_argument(
        "--utility-minimum-gain",
        type=float,
        default=0.05 / 255.0,
        help="Minimum local normalized-L1 gain required to route away from identity.",
    )
    parser.add_argument(
        "--utility-confidence-scale",
        type=float,
        default=0.10 / 255.0,
        help="Gain scale controlling confidence saturation in CRUR-v3/v4.",
    )
    parser.add_argument("--utility-specialist-weight", type=float, default=0.1)
    parser.add_argument("--utility-diversity-weight", type=float, default=0.01)
    parser.add_argument(
        "--utility-global-route-weight",
        type=float,
        default=1.0,
        help=(
            "Weight of training-only degradation-family supervision in "
            "CRUR-v5/v6 and DCFR."
        ),
    )
    parser.add_argument(
        "--utility-leakage-weight",
        type=float,
        default=0.05,
        help="Penalty for CRUR-v5 experts changing samples from another task family.",
    )
    parser.add_argument("--specialist-epochs", type=int, default=3)
    parser.add_argument("--router-epochs", type=int, default=3)
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Keep the pretrained AdaIR frozen during the CRUR joint stage.",
    )
    parser.add_argument(
        "--backbone-train-scope",
        choices=("all", "decoder"),
        default="all",
        help=(
            "When the backbone is not frozen, train all of it or only the "
            "decoder/refinement half (DCFR-v2)."
        ),
    )
    parser.add_argument(
        "--adapter-regression-weight",
        type=float,
        default=0.0,
        help="Penalty when an adapted sample has higher L1 error than its base output.",
    )
    parser.add_argument(
        "--adapter-residual-weight",
        type=float,
        default=0.0,
        help="Small trust-region penalty on the adapter-to-base output residual.",
    )
    parser.add_argument(
        "--route-teacher-epochs",
        type=int,
        default=0,
        help="Linearly decay task-route teacher forcing over this many DCFR-v2 epochs.",
    )
    parser.add_argument("--dcfr-local-route-weight", type=float, default=0.1)
    parser.add_argument("--dcfr-local-tv-weight", type=float, default=0.01)
    parser.add_argument("--dcfr-local-consistency-weight", type=float, default=0.05)
    parser.add_argument(
        "--cart-task-weight",
        type=float,
        default=0.01,
        help="Auxiliary five-family cross-entropy weight for CART-inspired variants.",
    )
    parser.add_argument(
        "--cart-balance-weight", type=float, default=None,
        help="Balance-loss weight: default 0 for CART V2 continuation, 0.01 for legacy variants.",
    )
    parser.add_argument("--cart-num-experts", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--cart-router-temperature", type=float, default=2.5)
    parser.add_argument("--cart-router-temperature-end", type=float, default=0.7)
    parser.add_argument("--cart-dense-epochs", type=int, default=0,
                        help="V2 expert warmup: train all experts before hard Top-K routing.")
    parser.add_argument("--cart-router-noise-scale", type=float, default=0.0,
                        help="V2 Gumbel amplitude before hard ranking, annealed separately from temperature.")
    parser.add_argument("--cart-noise-anneal-epochs", type=int, default=0,
                        help="V2 sparse-training epochs until routing noise reaches zero.")
    parser.add_argument("--cart-residual-warmup-epochs", type=int, default=3)
    parser.add_argument("--cart-residual-specialize-epochs", type=int, default=6)
    parser.add_argument("--cart-residual-router-weight", type=float, default=0.01)
    parser.add_argument("--cart-residual-expert-aux-weight", type=float, default=0.5,
                        help="V2 joint-stage expert reconstruction weight; must remain positive even under bypass.")
    parser.add_argument(
        "--cart-train-scope", choices=("adapters", "frequency"), default="adapters",
        help="With a frozen backbone, train new modules only or also adapt the three FreModules.",
    )
    parser.add_argument(
        "--cart-backbone-scope", choices=CART_BACKBONE_SCOPES, default="legacy",
        help="Explicit main-backbone scope; legacy preserves --freeze-backbone behavior.",
    )
    parser.add_argument(
        "--cart-backbone-lr", type=float, default=None,
        help="Separate LR for main-backbone parameters; required for explicit CART unfreezing.",
    )
    parser.add_argument(
        "--v5-focus-weak-experts",
        "--focus-weak-experts",
        dest="v5_focus_weak_experts",
        action="store_true",
        help=(
            "During CRUR-v5/v6 joint training, freeze the global router plus the "
            "dehaze/enhance experts and focus on denoise/derain/deblur."
        ),
    )
    parser.add_argument(
        "--v5-weak-expert-boost",
        "--weak-expert-boost",
        dest="v5_weak_expert_boost",
        type=float,
        default=1.0,
        help="Relative specialist-loss weight for denoise, derain and deblur.",
    )
    parser.add_argument("--init-backbone", type=Path, default=None)
    parser.add_argument(
        "--reference-backbone",
        type=Path,
        default=None,
        help=(
            "Fixed official checkpoint used for DCFR/CART validation deltas "
            "and DCFR regression protection."
        ),
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--fast-dev-run",
        nargs="?",
        const=1,
        type=int,
        default=0,
        metavar="BATCHES",
        help="Run 1 batch, or the supplied number of batches, without logging/checkpoints.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.model_variant.startswith("cart_residual_") and not (args.init_backbone or args.resume):
        raise ValueError("Residual experiments need --init-backbone with a complete V2 carrier, or --resume")
    if args.epochs <= args.warmup_epochs:
        raise ValueError("--epochs must be greater than --warmup-epochs")
    if args.samples_per_epoch and args.samples_per_epoch < args.batch_size:
        raise ValueError("--samples-per-epoch must be 0 or at least --batch-size")
    if args.new_module_lr is not None and args.new_module_lr <= 0:
        raise ValueError("--new-module-lr must be positive")
    if args.warmup_start_lr < 0:
        raise ValueError("--warmup-start-lr must be non-negative")
    if args.rain_crop_candidates < 1:
        raise ValueError("--rain-crop-candidates must be at least 1")
    if args.rain_region_loss_weight < 0 or args.rain_gradient_loss_weight < 0:
        raise ValueError("rain loss weights must be non-negative")
    if args.rain_mask_threshold < 0:
        raise ValueError("--rain-mask-threshold must be non-negative")
    if args.rain_mask_dilation < 1 or args.rain_mask_dilation % 2 == 0:
        raise ValueError("--rain-mask-dilation must be a positive odd integer")
    if min(
        args.utility_route_weight,
        args.utility_expert_weight,
        args.utility_balance_weight,
        args.utility_specialist_weight,
        args.utility_diversity_weight,
        args.utility_global_route_weight,
        args.utility_leakage_weight,
    ) < 0:
        raise ValueError("utility loss weights must be non-negative")
    if args.utility_temperature <= 0:
        raise ValueError("--utility-temperature must be positive")
    if args.utility_temperature_end <= 0:
        raise ValueError("--utility-temperature-end must be positive")
    if args.utility_window_size <= 0 or args.utility_window_size % 2 == 0:
        raise ValueError("--utility-window-size must be a positive odd integer")
    if args.utility_minimum_gain < 0:
        raise ValueError("--utility-minimum-gain must be non-negative")
    if args.utility_confidence_scale <= 0:
        raise ValueError("--utility-confidence-scale must be positive")
    if args.v5_weak_expert_boost <= 0:
        raise ValueError("--v5-weak-expert-boost must be positive")
    if not 0 <= args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be in [0, 1)")
    if args.validation_batch_size < 1:
        raise ValueError("--validation-batch-size must be positive")
    if args.check_val_every_n_epoch < 1:
        raise ValueError("--check-val-every-n-epoch must be positive")
    if args.validation_regression_penalty < 0:
        raise ValueError("--validation-regression-penalty must be non-negative")
    if args.adapter_regression_weight < 0 or args.adapter_residual_weight < 0:
        raise ValueError("adapter protection weights must be non-negative")
    if args.cart_task_weight < 0:
        raise ValueError("--cart-task-weight must be non-negative")
    if args.cart_balance_weight is None:
        args.cart_balance_weight = default_cart_balance_weight(args.model_variant)
    if not math.isfinite(args.cart_balance_weight) or args.cart_balance_weight < 0:
        raise ValueError("--cart-balance-weight must be finite/nonnegative")
    if min(args.cart_router_temperature, args.cart_router_temperature_end) <= 0:
        raise ValueError("CART router temperatures must be positive")
    if args.cart_dense_epochs < 0 or args.cart_noise_anneal_epochs < 0 or not 0 <= args.cart_router_noise_scale < float("inf"):
        raise ValueError("CART dense/noise settings must be finite/nonnegative")
    if args.model_variant in CART_V2_VARIANTS:
        if args.cart_dense_epochs + args.cart_noise_anneal_epochs >= args.epochs:
            raise ValueError("CART V2 requires at least one final deterministic sparse epoch")
        if args.cart_router_noise_scale > 0 and args.cart_noise_anneal_epochs == 0:
            raise ValueError("Positive CART routing noise requires --cart-noise-anneal-epochs")
    elif args.cart_dense_epochs or args.cart_router_noise_scale or args.cart_noise_anneal_epochs:
        raise ValueError("Dense/noise scheduling is only supported by CART V2 expert variants")
    if args.route_teacher_epochs < 0:
        raise ValueError("--route-teacher-epochs must be non-negative")
    validate_cart_backbone_options(
        args.model_variant, args.cart_backbone_scope, args.cart_backbone_lr, args.freeze_backbone,
    )
    if args.model_variant not in {"dcfr_v2", "dcfr_v3"} and args.backbone_train_scope != "all":
        raise ValueError("--backbone-train-scope decoder is only supported by dcfr_v2")
    if args.specialist_epochs < 0 or args.router_epochs < 0:
        raise ValueError("staged-training epoch counts must be non-negative")
    if (
        args.model_variant in {"crur_v2", "crur_v3", "crur_v4", "crur_v5", "crur_v6"}
        and args.specialist_epochs + args.router_epochs >= args.epochs
    ):
        raise ValueError("staged CRUR needs at least one joint-training epoch")
    if args.resume is not None and args.init_backbone is not None:
        raise ValueError("--resume and --init-backbone cannot be used together")
    if args.init_backbone is not None and not args.init_backbone.is_file():
        raise FileNotFoundError(args.init_backbone)
    if args.reference_backbone is not None and not args.reference_backbone.is_file():
        raise FileNotFoundError(args.reference_backbone)
    if (
        args.reference_backbone is not None
        and args.model_variant not in {"dcfr_v2", "dcfr_v3"}
        and not args.model_variant.startswith("cart_")
    ):
        raise ValueError("--reference-backbone is only supported by DCFR-v2/v3 and CART")

    pl.seed_everything(args.seed, workers=True)
    run_name = args.run_name or f"screen-v2-{args.model_variant}-seed{args.seed}"

    if args.logger == "csv":
        logger = CSVLogger(save_dir=args.log_dir, name=run_name)
    elif args.logger == "wandb":
        logger = WandbLogger(project=args.wandb_project, name=run_name)
    else:
        logger = False

    train_args = argparse.Namespace(**vars(args))
    train_args.dataset_split = "train"
    trainset = AdaIRTrainDataset(train_args)
    trainloader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        sampler=trainset.sampler,
        drop_last=True,
        pin_memory=args.accelerator != "cpu",
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        generator=(torch.Generator().manual_seed(args.seed)
                   if args.model_variant.startswith("cart_ablation_") else None),
    )
    valloader = None
    if args.validation_fraction > 0:
        validation_args = argparse.Namespace(**vars(args))
        validation_args.dataset_split = "validation"
        validationset = AdaIRTrainDataset(validation_args)
        valloader = DataLoader(
            validationset,
            batch_size=args.validation_batch_size,
            shuffle=False,
            drop_last=False,
            pin_memory=args.accelerator != "cpu",
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            generator=(torch.Generator().manual_seed(args.seed + 1)
                       if args.model_variant.startswith("cart_ablation_") else None),
        )

    model = AdaIRExperiment(
        model_variant=args.model_variant,
        learning_rate=args.lr,
        new_module_learning_rate=args.new_module_lr,
        warmup_epochs=args.warmup_epochs,
        warmup_start_lr=args.warmup_start_lr,
        max_epochs=args.epochs,
        utility_route_weight=args.utility_route_weight,
        utility_expert_weight=args.utility_expert_weight,
        utility_balance_weight=args.utility_balance_weight,
        utility_temperature=args.utility_temperature,
        utility_temperature_end=args.utility_temperature_end,
        utility_window_size=args.utility_window_size,
        utility_minimum_gain=args.utility_minimum_gain,
        utility_confidence_scale=args.utility_confidence_scale,
        utility_specialist_weight=args.utility_specialist_weight,
        utility_diversity_weight=args.utility_diversity_weight,
        utility_global_route_weight=args.utility_global_route_weight,
        utility_leakage_weight=args.utility_leakage_weight,
        specialist_epochs=args.specialist_epochs,
        router_epochs=args.router_epochs,
        freeze_backbone=args.freeze_backbone,
        sampling_strategy=args.sampling_strategy,
        rain_region_loss_weight=args.rain_region_loss_weight,
        rain_gradient_loss_weight=args.rain_gradient_loss_weight,
        rain_mask_threshold=args.rain_mask_threshold,
        rain_mask_dilation=args.rain_mask_dilation,
        init_backbone=args.init_backbone,
        v5_focus_weak_experts=args.v5_focus_weak_experts,
        v5_weak_expert_boost=args.v5_weak_expert_boost,
        validation_regression_penalty=args.validation_regression_penalty,
        backbone_train_scope=args.backbone_train_scope,
        adapter_regression_weight=args.adapter_regression_weight,
        adapter_residual_weight=args.adapter_residual_weight,
        route_teacher_epochs=args.route_teacher_epochs,
        reference_backbone=args.reference_backbone,
        dcfr_local_route_weight=args.dcfr_local_route_weight,
        dcfr_local_tv_weight=args.dcfr_local_tv_weight,
        dcfr_local_consistency_weight=args.dcfr_local_consistency_weight,
        cart_task_weight=args.cart_task_weight,
        cart_balance_weight=args.cart_balance_weight,
        cart_train_scope=args.cart_train_scope,
        cart_num_experts=args.cart_num_experts,
        cart_router_temperature=args.cart_router_temperature,
        cart_router_temperature_end=args.cart_router_temperature_end,
        cart_dense_epochs=args.cart_dense_epochs,
        cart_router_noise_scale=args.cart_router_noise_scale,
        cart_noise_anneal_epochs=args.cart_noise_anneal_epochs,
        cart_backbone_scope=args.cart_backbone_scope,
        cart_backbone_learning_rate=args.cart_backbone_lr,
        cart_residual_warmup_epochs=args.cart_residual_warmup_epochs,
        cart_residual_specialize_epochs=args.cart_residual_specialize_epochs,
        cart_residual_router_weight=args.cart_residual_router_weight,
        cart_residual_expert_aux_weight=args.cart_residual_expert_aux_weight,
    )
    checkpoint_dir = args.checkpoint_root / run_name
    checkpoint_callbacks = make_checkpoint_callbacks(
        checkpoint_dir, model_variant=args.model_variant,
        validation_fraction=args.validation_fraction, checkpoint_every=args.checkpoint_every,
        policy=args.checkpoint_policy, resume=args.resume is not None,
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        accumulate_grad_batches=args.accumulate_grad_batches,
        deterministic={"warn": "warn", "strict": True, "off": False}[
            args.deterministic
        ],
        # Algorithm search is unusually expensive for this many convolution
        # shapes on the laptop RTX 4060 and does not amortize in screening runs.
        benchmark=False,
        logger=logger,
        callbacks=[] if args.fast_dev_run else checkpoint_callbacks,
        log_every_n_steps=10,
        fast_dev_run=args.fast_dev_run,
        check_val_every_n_epoch=args.check_val_every_n_epoch,
        num_sanity_val_steps=0,
    )
    trainer.fit(
        model=model,
        train_dataloaders=trainloader,
        val_dataloaders=valloader,
        ckpt_path=str(args.resume) if args.resume else None,
        # PyTorch 2.6 defaults checkpoint loading to weights_only=True. A full
        # local Lightning resume also needs optimizer, scheduler, callbacks and
        # Path-valued hyperparameters, so trusted project checkpoints must use
        # the complete loader explicitly.
        weights_only=False if args.resume else None,
    )
    if (not args.fast_dev_run and trainer.is_global_zero and not trainer.interrupted
            and trainer.current_epoch >= args.epochs):
        completion = dict(status="complete", requested_epochs=args.epochs,
                          completed_epochs=trainer.current_epoch, global_step=trainer.global_step,
                          checkpoint_policy=args.checkpoint_policy,
                          finished_at_utc=datetime.now(timezone.utc).isoformat())
        (checkpoint_dir / "training_complete.json").write_text(json.dumps(completion, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()
