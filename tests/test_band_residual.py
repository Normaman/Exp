from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from experiments.band_residual.model import AdaIR, ARMS, DetailCorrection, join_bands, split_residual
from experiments.restoration_state.model import AdaIR as StateModel, analysis, synthesis
from net.model_frequency_expert_ablation import AdaIR as FixedModel

KWARGS = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 1, 2, 4])


def tiny(arm):
    return AdaIR(**KWARGS, configuration=f"band_residual_{arm}")


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("shape", [(8, 10), (7, 9)])
def test_true_image_band_layout_and_gradients(shape):
    image = torch.randn(2, 3, *shape, requires_grad=True)
    low, detail = split_residual(image)
    coefficients = join_bands(low, detail)
    torch.testing.assert_close(coefficients, analysis(image))
    output = synthesis(coefficients, shape)
    torch.testing.assert_close(output, image)
    output.square().mean().backward()
    torch.testing.assert_close(image.grad, 2 * image.detach() / image.numel())


@pytest.mark.parametrize("arm", ARMS)
def test_initial_equivalence_and_complete_native_resume(arm):
    torch.manual_seed(7)
    baseline = StateModel(**KWARGS, configuration="state_baseline").eval()
    with torch.no_grad():
        for module in (baseline.fre1, baseline.fre2, baseline.fre3):
            module.para1.fill_(.25)
    model = tiny(arm).eval()
    loaded = model.load_state_dict(baseline.state_dict(), strict=False)
    assert not loaded.unexpected_keys
    assert all(k.startswith(model.allowed_missing_from_original()) for k in loaded.missing_keys)
    image = torch.rand(2, 3, 32, 40)
    with torch.no_grad():
        torch.testing.assert_close(model(image), baseline(image), rtol=0, atol=0)
    replica = tiny(arm).eval()
    replica.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(model(image), replica(image), rtol=0, atol=0)


@pytest.mark.parametrize("arm", ARMS[1:])
def test_amp_two_step_backward_wakes_head_then_operator(arm):
    torch.manual_seed(18)
    model = tiny(arm)
    image, target = torch.rand(1, 3, 24, 32), torch.rand(1, 3, 24, 32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = F.l1_loss(model(image), target)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert model.band_rgb.layers[-1].weight.grad.norm() > 0
        if arm in {"conv", "high", "joint"}:
            assert model.band_detail.output.weight.grad.norm() > 0
        if step and arm in {"high", "joint"}:
            assert model.band_detail.condition[0].weight.grad.norm() > 0
            assert model.band_detail.aggregate.weight.grad.norm() > 0
        optimizer.step()


@pytest.mark.parametrize("arm", ["coarse", "conv", "high", "joint"])
def test_nonzero_branch_output_stays_in_assigned_image_bands(arm):
    model = tiny(arm).eval()
    with torch.no_grad():
        model.band_rgb.layers[-1].weight.normal_(std=.05)
        if hasattr(model, "band_detail"):
            model.band_detail.output.weight.normal_(std=.1)
        parts = model.forward_with_components(torch.rand(1, 3, 32, 40))
    coarse_ll, coarse_detail = split_residual(parts["coarse"])
    detail_ll, detail_bands = split_residual(parts["detail"])
    assert coarse_ll.norm() > 0
    torch.testing.assert_close(coarse_detail, torch.zeros_like(coarse_detail), rtol=0, atol=1e-7)
    torch.testing.assert_close(detail_ll, torch.zeros_like(detail_ll), rtol=0, atol=1e-7)
    if arm != "coarse":
        assert detail_bands.norm() > 0
    torch.testing.assert_close(parts["output"], parts["base"] + parts["coarse"] + parts["detail"])


def test_high_control_excludes_low_information_joint_depends_on_it():
    torch.manual_seed(5)
    joint = DetailCorrection(16, "joint")
    high = DetailCorrection(16, "high")
    high.load_state_dict(joint.state_dict())
    with torch.no_grad():
        joint.output.weight.normal_(std=.5)
        high.load_state_dict(joint.state_dict())
    low, hf = torch.randn(2, 16, 8, 10), torch.randn(2, 16, 8, 10)
    a, _ = high(low, hf)
    b, _ = high(low * -10 + 5, hf)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a, weights = joint(low, hf)
    b, _ = joint(low * -10 + 5, hf)
    assert (a-b).abs().max() > 1e-5
    torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:, 0]))


def test_capacity_rng_and_common_heads_are_controlled():
    models = {}
    rng = {}
    for arm in ARMS:
        torch.manual_seed(88)
        models[arm] = tiny(arm)
        rng[arm] = torch.rand(5)
    for arm in ARMS:
        torch.testing.assert_close(rng[arm], rng["baseline"], rtol=0, atol=0)
    for arm in ARMS[1:]:
        for key, value in models[arm].band_rgb.state_dict().items():
            torch.testing.assert_close(value, models["rgb"].band_rgb.state_dict()[key], rtol=0, atol=0)
    for key, value in models["joint"].band_detail.state_dict().items():
        torch.testing.assert_close(value, models["high"].band_detail.state_dict()[key], rtol=0, atol=0)
    count = lambda mode: sum(p.numel() for p in DetailCorrection(96, mode).parameters())
    assert count("high") == count("joint")
    assert abs(count("conv") / count("joint") - 1) < .03


def test_wrong_arm_partial_checkpoint_and_progressive_rgb_init_are_rejected():
    with pytest.raises(RuntimeError, match="different band-residual"):
        tiny("joint").load_state_dict(tiny("high").state_dict(), strict=False)
    state = tiny("joint").state_dict()
    del state["band_rgb.layers.0.weight"]
    with pytest.raises(RuntimeError, match="Incomplete/mismatched"):
        tiny("joint").load_state_dict(state, strict=False)
    state = FixedModel(**KWARGS, configuration="frequency_fixed").state_dict()
    del state["output.weight"]
    with pytest.raises(RuntimeError, match="Incomplete/mismatched"):
        tiny("joint").load_state_dict(state, strict=False)
    with pytest.raises(RuntimeError, match="not a progressive"):
        tiny("joint").load_state_dict(StateModel(**KWARGS, configuration="state_rgb").state_dict(), strict=False)
    # A completed native baseline may seed every new arm, but a trained RGB
    # or joint arm cannot silently become a different experiment.
    tiny("joint").load_state_dict(tiny("baseline").state_dict(), strict=False)


def test_branch_measurements_identify_harmful_detail_update():
    from experiments.band_residual.audit import measure_components
    base = torch.full((1, 3, 8, 8), .4)
    ll = torch.full((1, 3, 4, 4), .2)
    detail = torch.ones(1, 9, 4, 4) * .1
    coarse = synthesis(join_bands(ll, torch.zeros_like(detail)), (8, 8))
    hf = synthesis(join_bands(torch.zeros_like(ll), detail), (8, 8))
    values = measure_components(dict(base=base, coarse=coarse, detail=hf, output=base+coarse+hf), base+coarse)
    assert values["coarse_minus_base"] > 0
    assert values["detail_minus_base"] < 0
    assert values["lh_update_mse_gain"] < 0
    assert values["ll_update_mse_gain"] > 0


def test_recipe_and_groupwise_scheduler():
    from experiments.band_residual.run import parser, train_command, VARIANTS
    from experiments.band_residual.runtime import register
    from experiments.band_residual.train import lr_factor
    import train_experiment
    register()
    args = parser().parse_args([])
    for arm in ARMS:
        command = train_command(args, dict(arm=arm, run_name="unit"))
        cli = train_experiment.build_parser().parse_args(command[3:])
        assert cli.model_variant == VARIANTS[arm]
        assert cli.batch_size * cli.accumulate_grad_batches == 8
        assert cli.cart_backbone_scope == "decoder_latent" and cli.cart_train_scope == "frequency"
        assert cli.seed == 20261013 and cli.samples_per_epoch == 3072
        assert cli.cart_task_weight == cli.cart_balance_weight == 0
        assert cli.checkpoint_policy == "compact"
        resumed = train_command(args, dict(arm=arm, run_name="unit"), resume=True)
        assert "--resume" in resumed and "--init-backbone" not in resumed
    assert lr_factor(0, 5760) == pytest.approx(.1)
    assert lr_factor(384, 5760) == pytest.approx(1.)
    assert lr_factor(5760, 5760) == pytest.approx(.1)


def test_seeded_random_test_subset_and_absolute_evaluation_paths(tmp_path):
    from experiments.band_residual.run import parser, sample_plan, prepare_samples, evaluation_args, DATASETS
    from experiments.band_residual.runtime import setup
    setup()
    args = parser().parse_args(["--data-root", str(tmp_path / "data"), "--tasks", "deblur", "--max-test-images", "3"])
    source = args.data_root / "deblur/gopro"
    for folder in ("input", "target"):
        (source / folder).mkdir(parents=True)
        for i in range(12):
            (source / folder / f"scene_{i:03d}.png").touch()
    plan = sample_plan(args)
    assert plan == sample_plan(args)
    chosen = {Path(r["input"]).name for r in plan["tasks"]["deblur"]["samples"]}
    assert len(chosen) == 3 and chosen != {f"scene_{i:03d}.png" for i in range(3)}
    roots = prepare_samples(args, tmp_path / "output", plan)
    assert {p.name for p in (roots["deblur"] / "deblur/gopro/input").iterdir()} == chosen
    parsed, _ = evaluation_args(dict(id="joint", variant="cart_ablation_band_residual_joint", checkpoint=Path("a.ckpt")),
                                 DATASETS[-1], (tmp_path / "output").resolve(), roots)
    assert parsed.data_root.is_absolute() and parsed.ckpt.is_absolute()
    assert parsed.save_images and parsed.tile_size == 256 and parsed.tile_overlap == 32


def test_lightning_l1_scope_optimizer_and_full_resume(monkeypatch, tmp_path):
    import lightning.pytorch as pl
    import train_experiment
    from torch.utils.data import DataLoader
    from experiment_helpers import make_experiment
    from experiments.band_residual import train
    parameters = dict(make_experiment(monkeypatch, "decoder_latent").hparams)
    reference = tmp_path / "fixed.ckpt"
    torch.save(tiny("baseline").state_dict(), reference)
    parameters.update(model_variant="cart_ablation_band_residual_joint", cart_task_weight=0.,
        cart_balance_weight=0., new_module_learning_rate=1e-4, reference_backbone=reference)
    monkeypatch.setattr(train_experiment, "build_model", lambda *a, **kw: tiny("joint"))
    monkeypatch.setattr(train, "AdaIR", lambda *a, **kw: tiny("baseline"))
    model = train.BandExperiment(**parameters)
    assert not any(key.startswith("_reference_net") for key in model.state_dict())
    assert not model.net.encoder_level1[0].attn.qkv.weight.requires_grad
    assert model.net.latent[0].attn.qkv.weight.requires_grad
    assert model.net.decoder_level1[0].attn.qkv.weight.requires_grad
    assert model.net.fre3.frequency_refine.proj.weight.requires_grad
    assert not model.net.fre3.band_cutoff[-1].weight.requires_grad
    assert model.net.band_detail.condition[0].weight.requires_grad
    optimizer = model.configure_optimizers()["optimizer"]
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([5e-7, 1e-5, 2e-7])
    sample = (("synthetic", 0), torch.rand(3, 16, 24), torch.rand(3, 16, 24))
    loader = DataLoader([sample], batch_size=1)
    options = dict(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
                   enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
    first = pl.Trainer(max_epochs=1, **options)
    first.fit(model, train_dataloaders=loader)
    checkpoint = tmp_path / "resume.ckpt"
    first.save_checkpoint(checkpoint)
    second = pl.Trainer(max_epochs=2, **options)
    replica = train.BandExperiment(**parameters)
    second.fit(replica, train_dataloaders=loader, ckpt_path=checkpoint, weights_only=False)
    assert second.global_step == 2
    head = replica.net.band_detail.output.weight
    assert int(second.optimizers[0].state[head]["step"]) == 2
    assert second.lr_scheduler_configs[0].scheduler.last_epoch == 2
    assert train.resume_epoch(checkpoint, updates=1) == 1


def test_serial_suite_resumes_and_updates_paired_reports(monkeypatch, tmp_path):
    import csv
    from experiments.band_residual import run as suite
    from experiments.rgb_kba import run as common
    source = tmp_path / "fixed.ckpt"
    source.touch()
    args = suite.parser().parse_args(["--init-backbone", str(source), "--output-root", str(tmp_path / "results"),
                                     "--tasks", "enhance"])
    states = {arm: "new" for arm in ARMS}
    calls, completed = [], set()
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(suite, "configuration", lambda *a: {"version": 1})
    monkeypatch.setattr(suite, "initial_variant", lambda *a: suite.VARIANTS["baseline"])
    monkeypatch.setattr(suite, "sample_plan", lambda *a: {"tasks": {}})
    monkeypatch.setattr(suite, "prepare_samples", lambda *a: {"enhance": tmp_path})
    monkeypatch.setattr(suite, "reject_active_jobs", lambda: None)
    monkeypatch.setattr(suite, "training_status", lambda a, job: states[job["arm"]])
    monkeypatch.setattr(suite, "best_checkpoint", lambda job: tmp_path / f"{job['arm']}.ckpt")
    def fake_run(command, **kwargs):
        calls.append(command)
        if command[2].endswith(".train"):
            variant = command[command.index("--model-variant") + 1]
            states[next(arm for arm, v in suite.VARIANTS.items() if v == variant)] = "complete"
        else:
            completed.add(command[command.index("--result-name") + 1])
    monkeypatch.setattr(suite.subprocess, "run", fake_run)
    def read_piece(directory, parsed, dataset):
        if parsed.result_name not in completed:
            return None
        return [dict(dataset=dataset[0], input="same.png", target="same_clean.png", psnr=30., ssim=.9)]
    monkeypatch.setattr(common, "read_piece", read_piece)
    suite.run(args)
    assert len(calls) == 6 + 7
    output = args.output_root / args.tag
    with (output / "comparisons.csv").open() as f:
        comparisons = list(csv.DictReader(f))
    assert len(comparisons) == len(suite.PAIRS)
    assert all(float(row["psnr_delta"]) == 0 for row in comparisons)
    suite.run(args)
    assert len(calls) == 13  # No second training/evaluation on completed results.
    args.tag = "dry-only"
    args.dry_run = True
    suite.run(args)
    assert not (args.output_root / args.tag).exists()


def test_native_audit_reports_and_resumes_without_reloading_model(monkeypatch, tmp_path):
    import csv
    import sys
    from experiments.band_residual import audit
    from utils import dataset_utils
    model = tiny("joint")
    checkpoint = tmp_path / "native.ckpt"
    torch.save(dict(hyper_parameters=dict(model_variant="cart_ablation_band_residual_joint"),
                    state_dict={"net."+k: v for k, v in model.state_dict().items()}), checkpoint)
    class Dataset:
        sample_ids = [dict(de_type=0, clean_id="one"), dict(de_type=3, clean_id="two")]
        def __getitem__(self, index):
            x = torch.rand(3, 16, 24, generator=torch.Generator().manual_seed(index))
            return (str(index), self.sample_ids[index]["de_type"]), x, x * .8
    monkeypatch.setattr(dataset_utils, "AdaIRTrainDataset", lambda *a: Dataset())
    monkeypatch.setattr(dataset_utils, "validation_group_key", lambda row: row["clean_id"])
    monkeypatch.setattr(audit, "AdaIR", lambda *a, **kw: tiny("joint"))
    output = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["audit", "--ckpt", str(checkpoint), "--output", str(output),
                                    "--max-per-task", "1"])
    audit.main()
    with (output / "per_image.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert all(float(r["full_minus_base"]) == 0 for r in rows)
    monkeypatch.setattr(audit, "AdaIR", lambda *a, **kw: pytest.fail("Completed audit must not reload a model"))
    audit.main()
    with (output / "per_image.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 2
