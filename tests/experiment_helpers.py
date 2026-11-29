"""Shared lightweight AdaIRExperiment fixture for newer isolated studies."""

import torch

import train_experiment
from net.model_cart import AdaIR as CartAdaIR


def make_experiment(monkeypatch, scope="decoder", backbone_lr=2e-6, freeze=False):
    """Build a tiny non-expert carrier; newer tests only consume its hparams."""
    monkeypatch.setattr(
        train_experiment,
        "build_model",
        lambda *args, **kwargs: CartAdaIR(
            dim=8,
            num_blocks=[1, 1, 1, 1],
            num_refinement_blocks=1,
            heads=[1, 1, 2, 4],
            conditioning="mask",
            task_dim=8,
        ),
    )
    return train_experiment.AdaIRExperiment(
        model_variant="cart_mask",
        learning_rate=5e-6,
        new_module_learning_rate=1e-5,
        warmup_epochs=2,
        warmup_start_lr=1e-6,
        max_epochs=15,
        utility_route_weight=0.01,
        utility_expert_weight=0.05,
        utility_balance_weight=0.001,
        utility_temperature=0.01,
        utility_temperature_end=0.002,
        utility_window_size=7,
        utility_minimum_gain=0.0,
        utility_confidence_scale=1.0,
        utility_specialist_weight=0.1,
        utility_diversity_weight=0.01,
        utility_global_route_weight=1.0,
        utility_leakage_weight=0.05,
        specialist_epochs=0,
        router_epochs=0,
        freeze_backbone=freeze,
        sampling_strategy="uniform_restoration",
        rain_region_loss_weight=0.0,
        rain_gradient_loss_weight=0.0,
        rain_mask_threshold=0.02,
        rain_mask_dilation=3,
        init_backbone=None,
        cart_train_scope="frequency",
        cart_backbone_scope=scope,
        cart_backbone_learning_rate=backbone_lr,
    )
