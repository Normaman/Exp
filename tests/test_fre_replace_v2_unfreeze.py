import copy

import pytest
import torch

from experiments.local_band_transfer_v2 import unfreeze_run as run
from experiments.local_band_transfer_v2.unfreeze_train import audit_trainability, audit_encoder_gradients
from experiments.local_band_transfer_v2.adaptation_last_run import GROUPS

torch.set_num_threads(2)


def fixture_source():
    # Fixed-LR adaptation started at49; this checkpoint has completed50.
    transition = dict(completed_epochs=49, global_step=49 * 384,
        target_group_lrs=dict.fromkeys(GROUPS, 5e-6), total_epochs=99)
    cfg = dict(version=3, epochs=99, schedule="constant_adaptation", batch_size=8,
        accumulate=1, model_variant="cart_ablation_fre_replace_v2_proposal",
        transition=transition, source_recipe=dict(samples_per_epoch=3072, backbone_scope="decoder_latent"))
    saved = dict(epoch=49, global_step=50 * 384, fre_replace_v2_adaptation=copy.deepcopy(transition),
        state_dict=dict(encoder=torch.ones(2), decoder=torch.ones(3)),
        hyper_parameters=dict(model_variant=cfg["model_variant"], cart_backbone_scope="decoder_latent", max_epochs=99),
        optimizer_states=[dict(state={1: dict(step=torch.tensor(20.), exp_avg=torch.ones(3))},
            param_groups=[dict(name=n, lr=5e-6, initial_lr=5e-6, params=[i]) for i, n in enumerate(GROUPS)])],
        lr_schedulers=[dict(max_epochs=99, warmup_epochs=0, last_epoch=50,
            base_lrs=[5e-6]*3, _last_lr=[5e-6]*3)],
        loops={"fit_loop": {"epoch_loop.batch_progress": dict(is_last_batch=True, current=dict(completed=384))}})
    return saved, cfg


def test_default_full_scope_budget_and_microbatch():
    args = run.parser().parse_args([])
    assert args.batch_size == 4
    assert args.source_run == "fre-replace-v2-adapt-last-uniform5e6-50-v1"


def test_unfreeze_preserves_existing_ceiling_weights_moments_and_loop_progress():
    saved, cfg = fixture_source()
    before = copy.deepcopy(saved)
    transition = run.migrate_unfreeze(saved, cfg, 4)
    assert transition["completed_epochs"] == 50 and transition["total_epochs"] == 99
    assert transition["additional_epochs"] == 49  # NOT another50.
    assert saved["hyper_parameters"]["cart_backbone_scope"] == "all"
    assert saved["hyper_parameters"]["freeze_backbone"] is False
    assert saved["loops"] == before["loops"] and saved["global_step"] == before["global_step"]
    for name in saved["state_dict"]:
        assert torch.equal(saved["state_dict"][name], before["state_dict"][name])
    for k, v in before["optimizer_states"][0]["state"][1].items():
        assert torch.equal(v, saved["optimizer_states"][0]["state"][1][k])
    assert saved["optimizer_states"][0]["param_groups"] == before["optimizer_states"][0]["param_groups"]
    assert saved["lr_schedulers"] == before["lr_schedulers"]


@pytest.mark.parametrize("mutation", ["wrong_lr", "complete", "bad_batch", "wrong_schedule", "partial"])
def test_reject_invalid_unfreeze_transition(mutation):
    saved, cfg = fixture_source()
    if mutation == "wrong_lr": saved["optimizer_states"][0]["param_groups"][0]["lr"] = 1e-5
    if mutation == "complete": saved["epoch"] = 98
    if mutation == "wrong_schedule": cfg["schedule"] = "cosine"
    if mutation == "partial": saved["loops"]["fit_loop"]["epoch_loop.batch_progress"]["is_last_batch"] = False
    with pytest.raises((ValueError, RuntimeError)):
        run.migrate_unfreeze(saved, cfg, 3 if mutation == "bad_batch" else 4)


def test_full_native_command_does_not_reset_training_or_effective_batch(tmp_path):
    old = dict(train_root="/data/Train", lists_root="/data/lists", seed=20261201, samples_per_epoch=3072,
        sampling="uniform_restoration", tasks=["denoise_25", "derain", "dehaze", "deblur", "enhance"],
        patch_size=192, num_workers=2, precision="bf16-mixed", lr=5e-6, backbone_lr=5e-6,
        new_module_lr=5e-6, backbone_scope="all", validation_fraction=.1, init_ckpt="/official.ckpt")
    cfg = dict(source_recipe=old, run_name="full", model_variant="cart_ablation_fre_replace_v2_proposal",
        epochs=99, batch_size=4, accumulate=2, checkpoint_directory=str(tmp_path),
        prepared_checkpoint=str(tmp_path / "prepared.ckpt"))
    argv = run.command(cfg, tmp_path / "continuation.json")
    for option, value in [("--cart-backbone-scope", "all"), ("--epochs", "99"),
                          ("--batch-size", "4"), ("--accumulate-grad-batches", "2")]:
        assert argv[argv.index(option)+1] == value
    assert argv[argv.index("-m")+1].endswith("unfreeze_train")
    assert "--init-backbone" not in argv


def test_actual_v2_encoder_unfreezes_and_adam_group_membership_is_identical(monkeypatch):
    import inspect
    import train_experiment as shared
    from experiments.local_band_transfer_v2.model import AdaIR
    monkeypatch.setattr(shared, "build_model", lambda *args, **kwargs: AdaIR(
        dim=8, num_blocks=[1]*4, heads=[1]*4, num_refinement_blocks=1))
    opts = shared.build_parser().parse_args([])
    kwargs = {name: getattr(opts, name) for name, parameter in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items()
              if name != "self" and parameter.default is inspect.Parameter.empty and hasattr(opts, name)}
    kwargs.update(model_variant="cart_ablation_fre_replace_v2_proposal",
        cart_backbone_scope="decoder_latent", cart_backbone_learning_rate=5e-6,
        learning_rate=5e-6, new_module_learning_rate=5e-6,
        cart_train_scope="frequency", max_epochs=99, warmup_epochs=0, warmup_start_lr=0.)
    module = shared.AdaIRExperiment(**kwargs)
    old = module.configure_optimizers()["optimizer"]
    before = [[id(p) for p in g["params"]] for g in old.param_groups]
    x, y = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    module.loss_fn(module(x), y).backward(); old.step(); old.zero_grad(set_to_none=True)
    state = copy.deepcopy(old.state_dict())
    assert module.net.patch_embed.proj.weight.requires_grad is False
    module.hparams.cart_backbone_scope = "all"
    module._configure_cart_trainability()
    report = audit_trainability(module)
    assert report["trainable_encoder_latent_parameters"] > 0
    assert all(not p.requires_grad for n, p in module.net.named_parameters() if ".band_cutoff." in n)
    new = module.configure_optimizers()["optimizer"]
    assert [[id(p) for p in g["params"]] for g in new.param_groups] == before
    new.load_state_dict(state)
    with pytest.raises(RuntimeError, match="No backward gradient"):
        audit_encoder_gradients(module.net)
    module.loss_fn(module(x), y).backward()
    assert len(audit_encoder_gradients(module.net)) == 4
    weight = module.net.patch_embed.proj.weight
    assert weight not in new.state  # formerly frozen: lazy Adam state.
    first = weight.detach().clone()
    new.step()
    assert weight in new.state and not torch.equal(weight, first)
