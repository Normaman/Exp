import csv
import inspect
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from experiments.restoration_state.model import AdaIR as RGBModel
from experiments.restoration_state.objective import objective
from experiments.rgb_msfn.model import AdaIR, ARMS, MARKERS
from experiments.rgb_msfn.operators import MixedScaleFFN, parameter_count


KWARGS = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=2,
              heads=[1, 1, 2, 4], task_dim=8)


def carrier():
    torch.manual_seed(81)
    model = RGBModel(**KWARGS, configuration="state_rgb")
    with torch.no_grad():
        for head in model.state_updates:
            head.layers[-1].weight.normal_(0, .01)
        for head in model.state_feedback:
            head.weight.normal_(0, .01)
        for i in (1, 2, 3):
            getattr(model, f"fre{i}").para1.fill_(.1)
    return model.eval()


def tiny(arm):
    return AdaIR(**KWARGS, configuration=f"rgb_msfn_{arm}")


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("channels", [16, 48, 96, 192])
def test_parameter_and_conv_mac_match(bias, channels):
    single = MixedScaleFFN(channels, mode="single", bias=bias)
    multi = MixedScaleFFN(channels, mode="multi", bias=bias)
    a, b = single.profile(19, 23), multi.profile(19, 23)
    assert abs(a["parameters"] - b["parameters"]) / b["parameters"] < .01
    # Tiny biased layers have an unavoidable integer-width rounding error;
    # the actual 96-channel bias-free carrier matches both within 0.1%.
    assert abs(a["conv_macs"] - b["conv_macs"]) / b["conv_macs"] < (.02 if channels == 16 else .01)
    if channels == 96 and not bias:
        assert abs(a["conv_macs"] - b["conv_macs"]) / b["conv_macs"] < .001
    for mode, module in [("single", single), ("multi", multi)]:
        assert sum(p.numel() for p in module.parameters()) == parameter_count(
            channels, module.hidden, 3 if mode == "single" else 5, bias)
    assert single.branch_other.kernel_size == (3, 3)
    assert multi.branch_other.kernel_size == (5, 5)


def test_msfn_topology_matches_reference_equations_and_gradients():
    model = MixedScaleFFN(8, expansion=2, mode="multi").double()
    x = torch.randn(2, 8, 7, 9, dtype=torch.double, requires_grad=True)
    value = model.project_in(x)
    a, b = F.relu(model.branch3(value)).chunk(2, 1)
    c, d = F.relu(model.branch_other(value)).chunk(2, 1)
    expected = model.project_out(torch.cat((F.relu(model.mix3(torch.cat((a, c), 1))),
                                           F.relu(model.mix_other(torch.cat((b, d), 1)))), 1))
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    model(x).square().mean().backward()
    assert x.grad.norm() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("arm", ARMS)
def test_rgb_migration_only_replaces_two_ffns_native_roundtrip_and_amp(arm):
    rgb = carrier()
    model = tiny(arm).eval()
    report = model.load_state_dict(rgb.state_dict(), strict=False)
    assert not report.unexpected_keys
    assert all(key.startswith(model.allowed_missing_from_original()) for key in report.missing_keys)
    for key, value in rgb.state_dict().items():
        if arm != "control" and key.startswith(model.replacement_prefixes):
            continue
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    assert not any("local_update" in key for key in model.state_dict())
    assert sum(isinstance(m, MixedScaleFFN) for m in model.modules()) == (0 if arm == "control" else 2)
    x = torch.rand(1, 3, 32, 40)
    with torch.no_grad():
        actual, expected = model(x), rgb(x)
        if arm == "control":
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            assert (actual - expected).abs().max() > 1e-7  # NOT a zero-equivalent adapter.
    native = tiny(arm).eval()
    native.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(native(x), actual, rtol=0, atol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output, stages = model.forward_with_stages(x)
        loss, _ = objective(output, stages, torch.rand_like(x), "rgb")
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if arm != "control":
        for i in model.replaced_indices:
            assert model.refinement[i].ffn.project_out.weight.grad.norm() > 0


def test_migration_fails_closed_on_corrupt_wrong_arm_and_old_checkpoints():
    state = carrier().state_dict()
    with pytest.raises(RuntimeError, match="strict=False"):
        tiny("multi").load_state_dict(state)
    broken = state.copy()
    del broken["output.weight"]
    with pytest.raises(RuntimeError, match="complete RGB"):
        tiny("multi").load_state_dict(broken, strict=False)
    broken = state.copy()
    broken["_state_study_arm"] = torch.tensor(2)
    with pytest.raises(RuntimeError, match="RGB, not"):
        tiny("multi").load_state_dict(broken, strict=False)
    with pytest.raises(RuntimeError, match="different MSFN arm"):
        tiny("multi").load_state_dict(tiny("single").state_dict(), strict=False)
    broken = tiny("multi").state_dict()
    del broken["refinement.1.ffn.project_out.weight"]
    with pytest.raises(RuntimeError, match="native MSFN"):
        tiny("multi").load_state_dict(broken, strict=False)
    broken = tiny("multi").state_dict()
    broken[MARKERS[1]] = torch.tensor(20)
    with pytest.raises(RuntimeError, match="Incompatible MSFN"):
        tiny("multi").load_state_dict(broken, strict=False)


def test_new_blocks_do_not_change_shared_initial_weights_or_data_rng():
    models, streams = {}, {}
    for arm in ARMS:
        torch.manual_seed(88)
        models[arm] = tiny(arm)
        streams[arm] = torch.rand(6)
    for arm in ARMS:
        torch.testing.assert_close(streams[arm], streams["control"], rtol=0, atol=0)
        for key, value in models["control"].state_dict().items():
            if key.startswith(models[arm].replacement_prefixes) or key in MARKERS:
                continue
            torch.testing.assert_close(value, models[arm].state_dict()[key], rtol=0, atol=0)


def test_actual_trainer_groups_and_metadata(monkeypatch, tmp_path):
    import train_experiment
    from experiments.rgb_msfn.train import MSFNExperiment
    from experiments.rgb_kba import train as parent
    rgb = carrier()
    monkeypatch.setattr(parent, "RGBAdaIR", lambda **kw: carrier())
    monkeypatch.setattr(parent, "load_model_weights", lambda p: rgb.state_dict())
    monkeypatch.setattr(train_experiment, "load_model_weights", lambda p: rgb.state_dict())
    monkeypatch.setattr(train_experiment, "build_model", lambda *a, **kw: tiny("multi"))
    defaults = train_experiment.build_parser().parse_args([])
    renames = dict(learning_rate="lr", new_module_learning_rate="new_module_lr", max_epochs="epochs",
                   cart_backbone_learning_rate="cart_backbone_lr")
    kwargs = {}
    for name, value in inspect.signature(train_experiment.AdaIRExperiment.__init__).parameters.items():
        if name != "self" and hasattr(defaults, renames.get(name, name)):
            kwargs[name] = getattr(defaults, renames.get(name, name))
        elif name != "self" and value.default is inspect.Parameter.empty:
            raise AssertionError(name)
    kwargs.update(model_variant="cart_ablation_rgb_msfn_multi", init_backbone=Path("rgb.ckpt"),
                  reference_backbone=Path("rgb.ckpt"), cart_backbone_scope="decoder_latent",
                  cart_backbone_learning_rate=2e-6, learning_rate=5e-6,
                  new_module_learning_rate=1e-4, cart_train_scope="frequency")
    experiment = MSFNExperiment(**kwargs)
    groups = {g["name"]: g for g in experiment.configure_optimizers()["optimizer"].param_groups}
    params = dict(experiment.net.named_parameters())
    assert {id(p) for p in groups["new_modules"]["params"]} == {
        id(p) for name, p in params.items() if experiment.net.is_adapter_parameter(name)}
    assert params["refinement.1.ffn.branch3.weight"].requires_grad
    assert params["latent.0.attn.qkv.weight"].requires_grad
    assert not params["patch_embed.proj.weight"].requires_grad
    assert params["state_updates.0.layers.0.weight"].requires_grad
    assert not any(key.startswith("_reference_net") for key in experiment.state_dict())
    assert all(not p.requires_grad for p in experiment._reference_net.parameters())
    from lightning.pytorch.loggers import CSVLogger
    logger = CSVLogger(tmp_path, name="metadata")
    logger.log_hyperparams(experiment.hparams_initial)
    logger.save()
    import yaml
    saved = yaml.load((Path(logger.log_dir) / "hparams.yaml").read_text(), Loader=yaml.BaseLoader)
    assert saved["msfn_study_version"] == "1" and saved["kba_haze_tolerance"] == "0.02"


def test_initial_reference_is_real_candidate_and_never_test_selected(monkeypatch, tmp_path):
    from experiments.rgb_msfn import run
    args = run.parser().parse_args([])
    args.init_rgb = tmp_path / "rgb.ckpt"
    job = dict(arm="multi", run_name="run")
    monkeypatch.setattr(run, "training_status", lambda *a: "complete")
    monkeypatch.setattr(run, "best_checkpoint", lambda *a: tmp_path / "best.ckpt")
    for score, feasible, expected in [(-.01, 1, "rgb_initial"), (0, 1, "rgb_initial"),
                                      (.02, 1, "multi"), (.02, 0, "rgb_initial")]:
        monkeypatch.setattr(run, "validation_best", lambda *a: dict(
            val_score=str(score), val_haze_feasible=str(feasible), epoch="2"))
        assert run.selection(args, job)["selected"]["model"] == expected


def test_random_haze_sample_is_reproducible_preserves_source_and_rejects_collision(tmp_path):
    from experiments.rgb_msfn import run
    root = tmp_path / "data"
    for field in ("input", "target"):
        (root / "dehaze" / field).mkdir(parents=True)
    for i in range(150):
        (root / "dehaze/input" / f"{i:03d}_0.8_0.2.png").touch()
        (root / "dehaze/target" / f"{i:03d}.png").touch()
    args = run.parser().parse_args(["--data-root", str(root)])
    manifest = run.haze_sample(args)
    assert run.haze_sample(args) == manifest and manifest["num_images"] == 100
    assert {Path(r["input"]).name for r in manifest["samples"]} != {
        f"{i:03d}_0.8_0.2.png" for i in range(100)}
    output = tmp_path / "out"
    run.prepare_haze(output, manifest)
    run.prepare_haze(output, manifest)
    links = list((output / "sample_data/dehaze/input").iterdir())
    assert len(links) == 100 and all(p.is_symlink() for p in links)
    assert len(list((root / "dehaze/input").iterdir())) == 150
    (output / "sample_data/dehaze/input/extra.png").touch()
    with pytest.raises(RuntimeError, match="Unexpected haze"):
        run.prepare_haze(output, manifest)


def test_scene_clustered_paired_statistics():
    from experiments.rgb_msfn.run import paired_metrics
    rows = [dict(dataset="deblur_gopro", input=f"/root/GOPR01_11_00_{i:06d}.png", psnr=30, ssim=.9)
            for i in range(4)]
    changed = [{**r, "psnr": 30.1} for r in rows]
    result = paired_metrics(changed, rows)
    assert result["num_scenes"] == 1 and result["ci95_low"] is None
    assert result["psnr_delta"] == pytest.approx(.1)


def test_serial_queue_resume_and_report_updates_without_real_training(monkeypatch, tmp_path):
    from experiments.rgb_msfn import run
    source = tmp_path / "rgb.ckpt"
    source.touch()
    args = run.parser().parse_args(["--init-rgb", str(source), "--output-root", str(tmp_path / "out"),
                                   "--tasks", "denoise", "derain"])
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "configuration", lambda *a: {"version": 1})
    states = {arm: ("resume" if arm == "control" else "new") for arm in ARMS}
    monkeypatch.setattr(run, "training_status", lambda a, j: states[j["arm"]])
    monkeypatch.setattr(run, "validation_best", lambda j: None)
    monkeypatch.setattr(run, "best_checkpoint", lambda j: tmp_path / f"{j['arm']}.ckpt")
    monkeypatch.setattr(run.common, "reusable_reference", lambda *a: None)
    done, calls = set(), []
    def read(directory, parsed, dataset):
        if (parsed.model_variant, dataset[0]) in done:
            return [dict(dataset=dataset[0], input="/same/scene.png", psnr=30., ssim=.9)]
        return None
    monkeypatch.setattr(run.common, "read_piece", read)
    def execute(command, **kw):
        calls.append(command)
        variant = command[command.index("--model-variant") + 1]
        if command[2].endswith(".train"):
            states[variant.removeprefix("cart_ablation_rgb_msfn_")] = "complete"
        else:
            assert command[2] == "experiments.rgb_msfn.evaluate"
            assert "--save-images" in command
            name = command[command.index("--result-name") + 1]
            done.add((variant, name.split("--", 1)[1]))
    monkeypatch.setattr(run.subprocess, "run", execute)
    run.run(args)
    assert len(calls) == 3 + 4 * 4  # Three training arms; four models x four conditions.
    assert "--resume" in calls[0]
    assert all(c[2].endswith(".train") for c in calls[:3])
    selections = json.loads((tmp_path / "out/rgb-msfn-v1-b2/selection.json").read_text())
    assert all(c["selected"]["model"] == "rgb_initial" for c in selections["choices"])
    before = (tmp_path / "out/rgb-msfn-v1-b2/test_metrics.csv").read_text()
    calls.clear()
    run.run(args)
    assert not calls
    args.phase = "train"
    run.run(args)
    assert (tmp_path / "out/rgb-msfn-v1-b2/test_metrics.csv").read_text() == before
    args.output_root = tmp_path / "dry"
    args.dry_run = True
    run.run(args)
    assert not args.output_root.exists()


def test_batch_budget_and_safe_resume_command():
    from experiments.rgb_msfn import run
    for batch in (1, 2):
        args = run.parser().parse_args(["--batch-size", str(batch)])
        command = run.train_command(args, dict(arm="multi", run_name="test"), resume=True)
        value = lambda key: command[command.index(key) + 1]
        assert int(value("--batch-size")) * int(value("--accumulate-grad-batches")) == 8
        assert int(value("--samples-per-epoch")) == 3072
        assert value("--validation-batch-size") == "1"
        assert "--resume" in command and "--init-backbone" not in command


def test_native_png_evaluation_and_per_image_resume(monkeypatch, tmp_path):
    import sys
    import numpy as np
    from PIL import Image
    import evaluate_experiment as evaluator
    from experiments.rgb_msfn import evaluate, run
    from experiments.rgb_msfn.runtime import setup
    setup()
    for field in ("input", "target"):
        folder = tmp_path / "data/derain/Rain100L" / field
        folder.mkdir(parents=True)
        Image.fromarray(np.full((32, 40, 3), 100, dtype=np.uint8)).save(folder / "1.png")
    checkpoint = tmp_path / "native.ckpt"
    model = tiny("multi").eval()
    torch.save(dict(hyper_parameters={"model_variant": "cart_ablation_rgb_msfn_multi"},
        state_dict={"net." + key: value for key, value in model.state_dict().items()}), checkpoint)
    monkeypatch.setattr(evaluator, "build_model", lambda *a, **kw: tiny("multi"))
    cli = ["--ckpt", str(checkpoint), "--model-variant", "cart_ablation_rgb_msfn_multi",
           "--data-root", str(tmp_path / "data"), "--output-root", str(tmp_path / "out"),
           "--result-name", "native", "--tasks", "derain", "--cpu", "--save-images", "--resume-evaluation"]
    monkeypatch.setattr(sys, "argv", ["evaluate", *cli])
    evaluate.main()
    parsed = evaluator.build_parser().parse_args(cli)
    folder = parsed.output_root / parsed.model_variant / "native"
    rows = run.common.read_piece(folder, parsed, run.common.DATASETS[4])
    assert len(rows) == 1 and Path(rows[0]["restored"]).is_file()
    evaluate.main()
    manifest = json.loads((folder / "evaluation_manifest.json").read_text())
    assert "rgb_msfn_source_sha256" in manifest


def test_new_ffn_lightning_compact_checkpoint_and_full_optimizer_resume(monkeypatch, tmp_path):
    import lightning.pytorch as pl
    import train_experiment
    from torch.utils.data import DataLoader
    from experiment_helpers import make_experiment
    from experiments.rgb_msfn.train import MSFNExperiment
    from experiments.rgb_kba import train as parent
    kwargs = dict(make_experiment(monkeypatch, "decoder_latent").hparams)
    kwargs.update(model_variant="cart_ablation_rgb_msfn_multi", reference_backbone=Path("rgb.ckpt"),
                  cart_task_weight=0., cart_balance_weight=0., new_module_learning_rate=1e-4)
    rgb = carrier()
    monkeypatch.setattr(parent, "RGBAdaIR", lambda **kw: carrier())
    monkeypatch.setattr(parent, "load_model_weights", lambda p: rgb.state_dict())
    def build(*a, **kw):
        model = tiny("multi")
        model.load_state_dict(rgb.state_dict(), strict=False)
        return model
    monkeypatch.setattr(train_experiment, "build_model", build)
    generator = torch.Generator().manual_seed(91)
    samples = [((f"synthetic{task}", task), torch.rand(3, 16, 16, generator=generator),
                torch.rand(3, 16, 16, generator=generator)) for task in range(7)]
    trainloader, valloader = DataLoader(samples[3:4], batch_size=1), DataLoader(samples, batch_size=1)
    options = dict(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
                   enable_model_summary=False, num_sanity_val_steps=0)
    directory = tmp_path / "checkpoints"
    def callbacks(resume=False):
        return train_experiment.make_checkpoint_callbacks(directory,
            model_variant=kwargs["model_variant"], validation_fraction=.1, policy="compact", resume=resume)
    first = pl.Trainer(max_epochs=1, callbacks=callbacks(), **options)
    first.fit(MSFNExperiment(**kwargs), train_dataloaders=trainloader, val_dataloaders=valloader)
    last = directory / "last.ckpt"
    assert last.is_file() and len(list(directory.glob("best-macro-*.ckpt"))) == 1
    payload = torch.load(last, map_location="cpu", weights_only=False)
    assert payload["hyper_parameters"]["msfn_study_version"] == 1
    second = pl.Trainer(max_epochs=2, callbacks=callbacks(resume=True), **options)
    experiment = MSFNExperiment(**kwargs)
    second.fit(experiment, train_dataloaders=trainloader, val_dataloaders=valloader,
               ckpt_path=last, weights_only=False)
    assert second.global_step == 2
    parameter = experiment.net.refinement[1].ffn.project_out.weight
    assert int(second.optimizers[0].state[parameter]["step"]) == 2
    assert len(list(directory.glob("*.ckpt"))) == 2
