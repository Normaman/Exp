import inspect
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from experiments.restoration_state.model import AdaIR as RGBModel
from experiments.restoration_state.objective import objective
from experiments.rgb_kba.model import AdaIR, ARMS, LOCAL_PREFIX, NEW_PREFIXES
from experiments.rgb_kba.operators import KernelBasisAggregation, LocalCorrection
from experiments.rgb_kba.train import KBAExperiment, selection_metrics


KWARGS = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
              heads=[1, 1, 2, 4], task_dim=8)


def tiny(arm):
    return AdaIR(**KWARGS, configuration=f"rgb_kba_{arm}")


def carrier():
    torch.manual_seed(81)
    model = RGBModel(**KWARGS, configuration="state_rgb")
    with torch.no_grad():
        for module in (*model.state_proposals, *model.state_feedback):
            module.weight.normal_(0, .01)
        for head in model.state_updates:
            head.layers[-1].weight.normal_(0, .01)
        model.state_carry.fill_(.2)
        for level in (1, 2, 3):
            getattr(model, f"fre{level}").para1.fill_(.1)
    return model.eval()


def test_kernel_mixing_matches_explicit_pixel_kernels_and_gradients():
    torch.manual_seed(3)
    operator = KernelBasisAggregation(4, bases=3, groups=2).double()
    features = torch.randn(2, 4, 5, 7, dtype=torch.double, requires_grad=True)
    coefficients = torch.randn(2, 3, 5, 7, dtype=torch.double, requires_grad=True)
    actual = operator(features, coefficients)
    patches = F.unfold(features, 3, padding=1).reshape(2, 2, 2, 9, 35)
    kernels = torch.einsum("bmn,gmoik->bgoikn", coefficients.flatten(2),
                            operator.weight.reshape(2, 3, 2, 2, 9))
    expected = torch.einsum("bgoikn,bgikn->bgon", kernels, patches)
    expected += torch.einsum("bmn,gmo->bgon", coefficients.flatten(2), operator.bias)
    expected = expected.reshape_as(actual)
    torch.testing.assert_close(actual, expected)
    variables = (features, coefficients, operator.weight, operator.bias)
    a = torch.autograd.grad(actual.square().sum(), variables, retain_graph=True)
    b = torch.autograd.grad(expected.square().sum(), variables)
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right)


@pytest.mark.parametrize("arm", ARMS)
def test_trained_rgb_migration_zero_start_native_roundtrip_and_amp(arm):
    rgb = carrier()
    model = tiny(arm).eval()
    report = model.load_state_dict(rgb.state_dict(), strict=False)
    assert not report.unexpected_keys
    assert all(key.startswith(NEW_PREFIXES) for key in report.missing_keys)
    image = torch.rand(1, 3, 32, 40)
    with torch.no_grad():
        torch.testing.assert_close(model(image), rgb(image), rtol=0, atol=0)
    replica = tiny(arm).eval()
    replica.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(replica(image), model(image), rtol=0, atol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output, stages = model.forward_with_stages(image)
        loss, _ = objective(output, stages, torch.rand_like(image), "rgb")
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if arm != "control":
        assert model.fre3.frequency_refine.local_update.output.weight.grad.norm() > 0
    assert not model.is_adapter_parameter("state_updates.0.layers.0.weight")
    assert model.is_adapter_parameter(LOCAL_PREFIX + "output.weight")


def test_corrupt_wrong_arm_and_official_initialization_fail_closed():
    rgb = carrier().state_dict()
    broken = rgb.copy()
    del broken["state_updates.0.layers.0.weight"]
    with pytest.raises(RuntimeError, match="Incomplete/mismatched RGB"):
        tiny("cross").load_state_dict(broken, strict=False)
    from net.model_original import AdaIR as Original
    original = Original(**{key: value for key, value in KWARGS.items() if key != "task_dim"})
    with pytest.raises(RuntimeError, match="complete trained RGB"):
        tiny("cross").load_state_dict(original.state_dict(), strict=False)
    band = RGBModel(**KWARGS, configuration="state_band")
    with pytest.raises(RuntimeError, match="different restoration-state arm"):
        tiny("cross").load_state_dict(band.state_dict(), strict=False)
    with pytest.raises(RuntimeError, match="different RGB KBA arm"):
        tiny("cross").load_state_dict(tiny("high").state_dict(), strict=False)
    with pytest.raises(RuntimeError, match="Missing RGB KBA arm marker"):
        tiny("cross").load_state_dict(rgb, strict=True)
    broken = tiny("cross").state_dict()
    del broken[LOCAL_PREFIX + "output.weight"]
    with pytest.raises(RuntimeError, match="Incomplete/mismatched RGB"):
        tiny("cross").load_state_dict(broken, strict=False)


def test_control_rng_and_kba_parameter_initialization_are_matched():
    models, streams = {}, {}
    for arm in ARMS:
        torch.manual_seed(910)
        models[arm] = tiny(arm)
        streams[arm] = torch.rand(8)
    for arm in ARMS:
        torch.testing.assert_close(streams[arm], streams["control"], rtol=0, atol=0)
    for name, value in models["cross"].state_dict().items():
        if name != "_rgb_kba_arm":
            torch.testing.assert_close(value, models["high"].state_dict()[name], rtol=0, atol=0)


def test_high_only_excludes_low_and_cross_learns_local_conditions():
    for arm in ("cross", "high"):
        module = LocalCorrection(16, arm)
        # The zero output starts learning first; simulate its having opened.
        torch.nn.init.normal_(module.output.weight, std=.02)
        low = torch.randn(2, 16, 7, 9, requires_grad=True)
        high = torch.randn_like(low, requires_grad=True)
        module(low, high).square().mean().backward()
        assert module.condition[0].weight.grad.norm() > 0
        assert high.grad.norm() > 0
        if arm == "cross":
            assert low.grad.norm() > 0
        else:
            assert low.grad is None
    conv = LocalCorrection(96, "conv")
    cross = LocalCorrection(96, "cross")
    a, b = (sum(p.numel() for p in m.parameters()) for m in (conv, cross))
    assert abs(a - b) / b < .05


def test_validation_prioritizes_focus_and_protects_initial_rgb_haze():
    _, good = selection_metrics(dict(enumerate([.03, .03, .03, .08, -.01, 0., 0.])))
    _, bad = selection_metrics(dict(enumerate([.3, .3, .3, .8, -.03, 0., 0.])))
    assert good["val_score"] > bad["val_score"]
    assert good["val_haze_feasible"] == 1 and bad["val_haze_feasible"] == 0
    assert good["val_focus_improved"] == 1
    with pytest.raises(RuntimeError, match="all seven"):
        selection_metrics({3: 1.})


def test_frozen_rgb_reference_trainability_optimizer_and_logged_selection(monkeypatch):
    import train_experiment
    from experiments.rgb_kba import train
    # Exercise the actual trainer plumbing at tiny size without a training run.
    rgb = carrier()
    monkeypatch.setattr(train, "RGBAdaIR", lambda **kwargs: carrier())
    monkeypatch.setattr(train, "load_model_weights", lambda path: rgb.state_dict())
    monkeypatch.setattr(train_experiment, "load_model_weights", lambda path: rgb.state_dict())
    monkeypatch.setattr(train_experiment, "build_model", lambda variant, **kwargs: tiny("cross"))
    defaults = train_experiment.build_parser().parse_args([])
    renames = dict(learning_rate="lr", new_module_learning_rate="new_module_lr", max_epochs="epochs",
                   cart_backbone_learning_rate="cart_backbone_lr")
    kwargs = {}
    for name, parameter in inspect.signature(train_experiment.AdaIRExperiment.__init__).parameters.items():
        if name == "self":
            continue
        if hasattr(defaults, renames.get(name, name)):
            kwargs[name] = getattr(defaults, renames.get(name, name))
        elif parameter.default is inspect.Parameter.empty:
            raise AssertionError(f"Unhandled constructor argument: {name}")
    kwargs.update(model_variant="cart_ablation_rgb_kba_cross", init_backbone=Path("rgb.ckpt"),
                  reference_backbone=Path("rgb.ckpt"), cart_backbone_scope="decoder_latent",
                  cart_backbone_learning_rate=2e-6, learning_rate=5e-6,
                  new_module_learning_rate=1e-4, cart_train_scope="frequency")
    experiment = KBAExperiment(**kwargs)
    assert all(not p.requires_grad for p in experiment._reference_net.parameters())
    assert not any(key.startswith("_reference_net") for key in experiment.state_dict())
    params = dict(experiment.net.named_parameters())
    assert params["latent.0.attn.qkv.weight"].requires_grad
    assert not params["patch_embed.proj.weight"].requires_grad
    assert params[LOCAL_PREFIX + "condition.0.weight"].requires_grad
    assert params["state_updates.0.layers.0.weight"].requires_grad
    optimizer = experiment.configure_optimizers()["optimizer"]
    # Scheduler starts at warmup_start_lr; check configured initial group rates.
    groups = {group["name"]: group for group in optimizer.param_groups}
    assert {id(p) for p in groups["new_modules"]["params"]} == {
        id(p) for name, p in params.items() if name.startswith(LOCAL_PREFIX)}
    assert id(params["state_updates.0.layers.0.weight"]) in {
        id(p) for p in groups["frequency_shared"]["params"]}
    logged = {}
    monkeypatch.setattr(experiment, "log_dict", lambda values, **kwargs: logged.update(values))
    monkeypatch.setattr(experiment, "log", lambda name, value, **kwargs: logged.update({name: value}))
    experiment.on_validation_epoch_start()
    for task, stats in experiment._validation_stats.items():
        stats.update(count=2, psnr=61. if task == 3 else 60.1, base_psnr=60., ssim=1.8, base_ssim=1.8)
    experiment.on_validation_epoch_end()
    assert logged["val_focus_improved"] == 1
    assert experiment.hparams.reference_backbone == Path("rgb.ckpt")
    assert experiment.hparams_initial["kba_haze_tolerance"] == .02
    assert experiment.hparams_initial["kba_selection_version"] == 1


def test_paired_metrics_reject_mismatched_ids_and_detect_gain():
    from experiments.rgb_kba.run import paired_metrics
    def rows(offset):
        return [dict(dataset="test", input=f"/images/{i}.png", psnr=30 + i + offset, ssim=.9)
                for i in range(5)]
    result = paired_metrics(rows(.1), rows(0))
    assert result["wins"] == 5 and result["psnr_delta"] == pytest.approx(.1)
    assert result["ci95_low"] > 0
    with pytest.raises(RuntimeError, match="different test images"):
        paired_metrics(rows(0)[:-1], rows(0))


def test_queue_serial_resume_per_condition_reports_and_readonly_dry_run(monkeypatch, tmp_path):
    from experiments.rgb_kba import run as suite
    source = tmp_path / "rgb.ckpt"
    source.touch()
    args = suite.parser().parse_args(["--init-rgb", str(source), "--output-root", str(tmp_path / "out"),
                                      "--tasks", "denoise", "derain"])
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(suite, "configuration", lambda args: {"version": 1})
    states = {arm: ("resume" if arm == "control" else "new") for arm in ARMS}
    monkeypatch.setattr(suite, "training_status", lambda args, job: states[job["arm"]])
    monkeypatch.setattr(suite, "best_checkpoint", lambda job: tmp_path / f"{job['arm']}.ckpt")
    monkeypatch.setattr(suite, "reusable_reference", lambda *a: None)
    evaluations, calls = set(), []
    def read(directory, parsed, dataset):
        key = (parsed.model_variant, dataset[0])
        if key in evaluations:
            return [dict(dataset=dataset[0], input="/same/scene.png", psnr=30., ssim=.9)]
        return None
    monkeypatch.setattr(suite, "read_piece", read)
    def execute(command, **kwargs):
        calls.append(command)
        variant = command[command.index("--model-variant") + 1]
        if command[2].endswith(".train"):
            states[variant.removeprefix("cart_ablation_rgb_kba_")] = "complete"
        else:
            result = command[command.index("--result-name") + 1]
            evaluations.add((variant, result.split("--", 1)[1]))
    monkeypatch.setattr(suite.subprocess, "run", execute)
    suite.run(args)
    assert all(call[2].endswith(".train") for call in calls[:4])
    assert "--resume" in calls[0] and "--init-backbone" not in calls[0]
    assert len(calls) == 4 + 4 * 5  # Three noise conditions + rain, five models.
    assert (tmp_path / "out/rgb-kba-v1-b2/comparisons.csv").is_file()
    calls.clear()
    suite.run(args)
    assert not calls
    args.output_root = tmp_path / "dry"
    args.dry_run = True
    suite.run(args)
    assert not args.output_root.exists()


def test_microbatch_configuration_keeps_sample_and_update_budgets():
    from experiments.rgb_kba import run as suite
    job = {"arm": "cross", "run_name": "test"}
    for batch in (1, 2):
        args = suite.parser().parse_args(["--batch-size", str(batch)])
        command = suite.train_command(args, job)
        micro = int(command[command.index("--batch-size") + 1])
        accumulation = int(command[command.index("--accumulate-grad-batches") + 1])
        samples = int(command[command.index("--samples-per-epoch") + 1])
        assert micro == batch and micro * accumulation == 8
        assert samples == 3072 and samples // micro // accumulation == 384
        assert command[command.index("--validation-batch-size") + 1] == "1"


def test_native_evaluator_saves_png_and_validates_resumable_piece(monkeypatch, tmp_path):
    import numpy as np
    from PIL import Image
    import sys
    import evaluate_experiment as evaluator
    from experiments.rgb_kba import evaluate, run as suite
    from experiments.rgb_kba.runtime import setup
    setup()
    for folder in ("input", "target"):
        directory = tmp_path / "data/derain/Rain100L" / folder
        directory.mkdir(parents=True)
        Image.fromarray(np.full((32, 40, 3), 100, dtype=np.uint8)).save(directory / "1.png")
    checkpoint = tmp_path / "native.ckpt"
    model = tiny("cross").eval()
    torch.save({"hyper_parameters": {"model_variant": "cart_ablation_rgb_kba_cross"},
                "state_dict": {"net." + key: value for key, value in model.state_dict().items()}}, checkpoint)
    monkeypatch.setattr(evaluator, "build_model", lambda *a, **kwargs: tiny("cross"))
    cli = ["--ckpt", str(checkpoint), "--model-variant", "cart_ablation_rgb_kba_cross",
           "--data-root", str(tmp_path / "data"), "--output-root", str(tmp_path / "out"),
           "--result-name", "native", "--tasks", "derain", "--cpu", "--save-images", "--resume-evaluation"]
    monkeypatch.setattr(sys, "argv", ["evaluate", *cli])
    evaluate.main()
    parsed = evaluator.build_parser().parse_args(cli)
    directory = parsed.output_root / parsed.model_variant / "native"
    rows = suite.read_piece(directory, parsed, suite.DATASETS[4])
    assert len(rows) == 1 and Path(rows[0]["restored"]).is_file()
    # Re-entering the evaluator adopts only the verified saved image.
    evaluate.main()
    manifest = json.loads((directory / "evaluation_manifest.json").read_text())
    assert "rgb_kba_source_sha256" in manifest


def test_lightning_selection_compact_checkpoint_and_optimizer_resume(monkeypatch, tmp_path):
    import lightning.pytorch as pl
    import train_experiment
    import yaml
    from torch.utils.data import DataLoader
    from experiment_helpers import make_experiment
    from experiments.rgb_kba import train
    kwargs = dict(make_experiment(monkeypatch, "decoder_latent").hparams)
    kwargs.update(model_variant="cart_ablation_rgb_kba_cross", reference_backbone=Path("rgb.ckpt"),
                  cart_task_weight=0., cart_balance_weight=0., new_module_learning_rate=1e-4)
    rgb = carrier()
    monkeypatch.setattr(train, "RGBAdaIR", lambda **kw: carrier())
    monkeypatch.setattr(train, "load_model_weights", lambda path: rgb.state_dict())
    def build(*args, **kw):
        model = tiny("cross")
        model.load_state_dict(rgb.state_dict(), strict=False)
        return model
    monkeypatch.setattr(train_experiment, "build_model", build)
    generator = torch.Generator().manual_seed(71)
    samples = [((f"synthetic{task}", task), torch.rand(3, 16, 16, generator=generator),
                torch.rand(3, 16, 16, generator=generator)) for task in range(7)]
    trainloader = DataLoader(samples[3:4], batch_size=1)
    valloader = DataLoader(samples, batch_size=1)
    options = dict(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
                   enable_model_summary=False, num_sanity_val_steps=0)
    directory = tmp_path / "checkpoints"
    def callbacks(resume=False):
        return train_experiment.make_checkpoint_callbacks(directory,
            model_variant=kwargs["model_variant"], validation_fraction=.1, policy="compact", resume=resume)
    csv_logger = pl.loggers.CSVLogger(str(tmp_path), name="logs")
    first = pl.Trainer(max_epochs=1, callbacks=callbacks(), **{**options, "logger": csv_logger})
    first.fit(KBAExperiment(**kwargs), train_dataloaders=trainloader, val_dataloaders=valloader)
    logged = yaml.load((Path(csv_logger.log_dir) / "hparams.yaml").read_text(), Loader=yaml.BaseLoader)
    assert float(logged["kba_haze_tolerance"]) == .02
    assert int(logged["kba_selection_version"]) == 1
    last = directory / "last.ckpt"
    assert last.is_file() and len(list(directory.glob("best-macro-*.ckpt"))) == 1
    payload = torch.load(last, map_location="cpu", weights_only=False)
    assert payload["hyper_parameters"]["model_variant"] == kwargs["model_variant"]
    assert payload["hyper_parameters"]["reference_backbone"] == Path("rgb.ckpt")
    second = pl.Trainer(max_epochs=2, callbacks=callbacks(resume=True), **options)
    model = KBAExperiment(**kwargs)
    second.fit(model, train_dataloaders=trainloader, val_dataloaders=valloader,
               ckpt_path=last, weights_only=False)
    assert second.global_step == 2
    state = second.optimizers[0].state[model.net.fre3.frequency_refine.local_update.output.weight]
    assert int(state["step"]) == 2
    assert len(list(directory.glob("best-macro-*.ckpt"))) == 1
