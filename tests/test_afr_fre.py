"""Mechanism/shape/loading tests only; never launch a real dataset training job."""
import copy

import pytest
import torch

from experiments.afr_fre.model import AdaIR, optimizer_groups
from experiments.afr_fre.operators import (
    ARMS, AdaptiveFrequencyRecombination, SubbandCompensation, AFRFre, haar_analysis, haar_synthesis,
)
from net.model_original import AdaIR as OriginalAdaIR


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(2)
    torch.manual_seed(23)


@pytest.mark.parametrize("shape", [(2, 8, 12, 14), (1, 8, 3, 5), (1, 8, 1, 1)])
def test_signed_haar_reconstruction_and_autograd(shape):
    x = torch.randn(*shape, requires_grad=True)
    bands, size = haar_analysis(x)
    restored = haar_synthesis(bands, size)
    torch.testing.assert_close(restored, x, rtol=2e-6, atol=3e-7)
    restored.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_afrm_really_transfers_source_content():
    op = AdaptiveFrequencyRecombination(4)
    with torch.no_grad():
        op.mix.weight.zero_()
        op.mix.bias.fill_(-20)
        # All target bands read source band 1, including other-band targets.
        for target in range(4):
            op.mix.bias[target * 4 + 1] = 20
        op.alpha_logit.fill_(20)
    z = torch.zeros(1, 4, 4, 8, 8)
    z[:, 1] = 2
    output, stats = op(z)
    torch.testing.assert_close(output, torch.full_like(z, 2), atol=1e-6, rtol=0)
    identity, _ = op(z, "no_recombination")
    torch.testing.assert_close(identity, z)
    assert float(stats["cross_band_mass"]) > .7


@pytest.mark.parametrize("arm", ARMS)
def test_all_enabled_paths_get_first_backward_gradients(arm):
    op = AFRFre(8, arm)
    current, encoder = torch.randn(2, 8, 11, 13), torch.randn(2, 8, 11, 13, requires_grad=True)
    result = op(current, encoder)
    assert result.shape == current.shape
    (result - current * .8).square().mean().backward()
    for name, p in op.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
    if arm != "afrm":
        assert encoder.grad is not None and encoder.grad.abs().sum() > 0


def test_common_modules_have_paired_initial_weights():
    weights = {}
    for arm in ARMS:
        torch.manual_seed(7)
        op = AFRFre(8, arm)
        weights[arm] = op.state_dict()
    for arm in ("afrm", "scb"):
        for key, value in weights[arm].items():
            torch.testing.assert_close(value, weights["full"][key], rtol=0, atol=0)


def test_interventions_are_reversible_and_not_hidden_by_output_projection():
    op = AFRFre(8).eval()
    current, encoder = torch.randn(1, 8, 32, 32), torch.randn(1, 8, 32, 32)
    state = copy.deepcopy(op.state_dict())
    with torch.no_grad():
        native = op(current, encoder)
        for mode in ("off", "no_recombination", "no_compensation", "shuffle_encoder", "shuffle_mix"):
            op.audit = mode
            altered = op(current, encoder)
            assert (altered - native).square().mean() > 1e-12, mode
            if mode == "off":
                torch.testing.assert_close(altered, current, rtol=0, atol=0)
        op.audit = "native"
        torch.testing.assert_close(op(current, encoder), native, rtol=0, atol=0)
    for k, value in op.state_dict().items():
        torch.testing.assert_close(value, state[k], rtol=0, atol=0)


def tiny(**kwargs):
    return AdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 2, 4, 8], **kwargs)


def test_official_loading_is_explicit_and_no_legacy_paths_remain():
    original = OriginalAdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 2, 4, 8])
    net = tiny()
    missing = net.load_state_dict(original.state_dict(), strict=False)
    assert not missing.unexpected_keys
    assert all(k.startswith(("fre1.", "fre2.", "fre3.", "_afr_fre_")) for k in missing.missing_keys)
    assert len(net.discarded_official_fre_keys) > 0
    assert len(net.transferred_output_scale_keys) == 6
    for i in (1, 2, 3):
        torch.testing.assert_close(getattr(net, f"fre{i}").skip_scale, original.state_dict()[f"fre{i}.para2"])
        torch.testing.assert_close(getattr(net, f"fre{i}").change_scale, original.state_dict()[f"fre{i}.para1"])
    assert not any(any(tag in n for tag in ("channel_cross", "frequency_refine", "rate_conv", "band_cutoff"))
                   for n, _ in net.named_parameters())
    for k, v in net.state_dict().items():
        if not k.startswith(("fre1.", "fre2.", "fre3.", "_afr_fre_")):
            torch.testing.assert_close(v, original.state_dict()[k], rtol=0, atol=0)
    incomplete = original.state_dict()
    incomplete.pop("output.weight")
    with pytest.raises(RuntimeError, match="complete original"):
        net.load_state_dict(incomplete, strict=False)


def test_roundtrip_arm_marker_and_optimizer_coverage():
    net = tiny()
    clone = tiny()
    clone.load_state_dict(net.state_dict())
    with pytest.raises(RuntimeError, match="arm/key mismatch"):
        tiny(configuration="afr_fre_afrm").load_state_dict(net.state_dict())
    groups = optimizer_groups(net, 5e-6, 5e-5)
    assert len(groups) == 2
    assert all(p.requires_grad for p in net.parameters())
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(net.parameters()))
    x = torch.randn(1, 3, 24, 40)
    torch.testing.assert_close(net(x), clone(x))
    net(x).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_isa_is_four_band_attention_not_spatial_tokens():
    op = SubbandCompensation(8)
    z = torch.randn(2, 4, 8, 7, 9)
    y, stats = op(z)
    assert y.shape == z.shape
    assert 0 < float(stats["isa_entropy"]) <= 1.386295


def test_cpu_bfloat16_autocast():
    op = AFRFre(8)
    x, e = torch.randn(1, 8, 10, 14), torch.randn(1, 8, 10, 14)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = op(x, e)
        loss = result.square().mean()
    loss.backward()
    assert torch.isfinite(result).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in op.parameters())


def test_cli_does_not_register_or_launch_training_on_import():
    from utils.model_factory import MODEL_MODULES
    from experiments.afr_fre.run import parser
    args = parser().parse_args([])
    assert args.arms == ["full"] and args.epochs == 20
    assert args.backbone_lr == 5e-6 and args.new_module_lr == 5e-5
    assert "cart_ablation_afr_fre_full" not in MODEL_MODULES


@pytest.mark.parametrize("runtime", ["native", "lean"])
def test_synthetic_cpu_checkpoint_and_resume(tmp_path, monkeypatch, runtime):
    """Two tiny synthetic optimizer steps, NOT a real experiment training job."""
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, Dataset
    from experiments.afr_fre import train
    from train_experiment import make_latest_checkpoint, CompactCheckpointResume

    def original():
        return OriginalAdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 2, 4, 8])

    source = original().state_dict()
    # An untrained original has zero para1 and would deliberately disable ALL
    # new corrections after output-gain transfer. Simulate trained gains here.
    for i in (1, 2, 3):
        source[f"fre{i}.para1"].fill_(.1)
        source[f"fre{i}.para2"].fill_(.9)
    monkeypatch.setattr(train, "AdaIR", lambda **kwargs: tiny(**kwargs))
    monkeypatch.setattr(train, "OriginalAdaIR", original)
    monkeypatch.setattr(train, "load_model_weights", lambda path: source)
    results, checkpoints = tmp_path / "results", tmp_path / "checkpoints"
    monkeypatch.setattr(train, "directories", lambda cfg: (results, checkpoints))
    cfg = dict(arm="full", tag="synthetic", init_ckpt="unused", seed=3, epochs=2,
        backbone_lr=5e-6, new_lr=5e-5, source_sha256="synthetic", patch_size=24,
        train_root="synthetic", lists_sha256={}, code_sha256={})

    class Pairs(Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, i):
            x = torch.rand(3, 24, 24, generator=torch.Generator().manual_seed(i))
            return [str(i), (1, 3, 4, 5, 6)[i], f"content{i}"], x, x * .8

    loader = DataLoader(Pairs(), batch_size=1)

    def trainer(max_epochs, resume=False):
        best = ModelCheckpoint(dirpath=checkpoints, filename="best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}",
            monitor="val_macro_delta_psnr", mode="max", save_top_k=1, auto_insert_metric_name=False,
            save_on_train_epoch_end=False)
        callbacks = [best, make_latest_checkpoint(checkpoints)]
        if resume:
            callbacks.insert(0, CompactCheckpointResume(best))
        return pl.Trainer(accelerator="cpu", max_epochs=max_epochs, logger=False, callbacks=callbacks,
            limit_train_batches=1, num_sanity_val_steps=0 if resume else -1, enable_progress_bar=False,
            enable_model_summary=False, default_root_dir=tmp_path)

    first = train.StudyExperiment(cfg)
    trainer(1).fit(first, train_dataloaders=loader, val_dataloaders=loader)
    assert (results / "initial_metrics.json").is_file()
    assert (results / "first_backward.json").is_file()
    assert (checkpoints / "last.ckpt").is_file()
    if runtime == "lean":
        from experiments.afr_fre.fast_train import experiment_class
        second = experiment_class("lean")(cfg)
    else:
        second = train.StudyExperiment(cfg)
    trainer(2, True).fit(second, train_dataloaders=loader, val_dataloaders=loader,
                         ckpt_path=checkpoints / "last.ckpt", weights_only=False)
    assert second.global_step == 2
    if runtime == "lean":
        assert second.runtime_transition == "legacy_native_to_equivalent_runtime"
        saved = torch.load(checkpoints / "last.ckpt", map_location="cpu", weights_only=False)
        assert saved["afr_fre_fast_runtime"] == second.fast_runtime
        assert saved["afr_fre_recipe_sha256"] == train.identity(cfg)
        assert saved["optimizer_states"][0]["state"]
    assert len(list(checkpoints.glob("best-macro-*.ckpt"))) == 1
    import json
    history = json.loads((results / "history.json").read_text())
    assert [r["phase_epoch"] for r in history] == [1, 2]
    assert history[1]["reference_cache"]["hits"] == 5
    assert history[1]["lr"] == {"pretrained_backbone": 5e-6, "afr_replacements": 5e-5}
