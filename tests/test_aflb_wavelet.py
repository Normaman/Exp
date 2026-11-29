import csv
import inspect
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from net.model_original import AdaIR as Original
from net.model_frequency_expert_ablation import AdaIR as FixedAdaIR
from experiments.aflb_wavelet.model import AdaIR, ARMS, SCOPES, MARKERS
from experiments.aflb_wavelet.operators import analysis, synthesis, SharedKernelBases, WaveletAFLB

KWARGS = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=2, heads=[1, 1, 2, 4])


def official():
    torch.manual_seed(73)
    model = Original(**KWARGS).eval()
    with torch.no_grad():
        for i in (1, 2, 3):
            getattr(model, f"fre{i}").para1.fill_(.2)
    return model


def tiny(arm, scope="fre3"):
    return AdaIR(**KWARGS, task_dim=8, configuration=f"wavelet_{scope}_{arm}")


@pytest.mark.parametrize("basis", ["haar", "packed"])
@pytest.mark.parametrize("shape", [(8, 10), (7, 9), (1, 1)])
def test_signed_transform_roundtrip_and_gradient(basis, shape):
    x = torch.randn(2, 5, *shape, requires_grad=True)
    low, high = analysis(x, basis)
    actual = synthesis(low, high, shape, basis)
    torch.testing.assert_close(actual, x, rtol=1e-5, atol=1e-6)
    actual.square().mean().backward()
    torch.testing.assert_close(x.grad, 2 * x.detach() / x.numel(), rtol=1e-5, atol=1e-6)
    if basis == "haar" and not any(n % 2 for n in shape):
        torch.testing.assert_close(low.square().sum() + high.square().sum(), x.square().sum())
        assert high.min() < 0 and high.max() > 0


def test_kernel_responses_match_explicit_mixed_kernels_and_gradients():
    module = SharedKernelBases(4, bases=3, groups=2).double()
    x = torch.randn(2, 4, 5, 7, dtype=torch.double, requires_grad=True)
    coefficients = torch.randn(2, 3, 5, 7, dtype=torch.double, requires_grad=True)
    actual = module(x, coefficients)
    patches = F.unfold(x, 3, padding=1).reshape(2, 2, 2, 9, 35)
    kernels = torch.einsum("bmn,gmoik->bgoikn", coefficients.flatten(2),
                           module.weight.reshape(2, 3, 2, 2, 9))
    expected = torch.einsum("bgoikn,bgikn->bgon", kernels, patches)
    expected += torch.einsum("bmn,gmo->bgon", coefficients.flatten(2), module.bias)
    torch.testing.assert_close(actual, expected.reshape_as(actual))
    variables = (x, coefficients, module.weight, module.bias)
    a = torch.autograd.grad(actual.square().sum(), variables, retain_graph=True)
    b = torch.autograd.grad(expected.square().sum(), variables)
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right)


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("arm", ARMS)
def test_official_migration_native_roundtrip_initialization_and_amp(scope, arm):
    source = official().state_dict()
    model = tiny(arm, scope).eval()
    report = model.load_state_dict(source, strict=False)
    assert not report.unexpected_keys
    assert all(k.startswith(model.allowed_missing_from_original()) for k in report.missing_keys)
    assert not any("state_updates" in k or "experts" in k or "task_feature" in k for k in model.state_dict())
    for key, value in source.items():
        if model.replacement_prefixes and key.startswith(model.replacement_prefixes):
            continue
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    x = torch.rand(1, 3, 32, 40)
    reference = tiny("identity" if arm != "control" else "control", scope).eval()
    reference.load_state_dict(source, strict=False)
    with torch.no_grad():
        torch.testing.assert_close(model(x), reference(x), rtol=0, atol=0)
    if arm == "joint":
        # Simulate the output head opening; native resume must retain internals.
        for s in model.scales:
            torch.nn.init.normal_(getattr(model, s).output.weight, std=.02)
    native = tiny(arm, scope).eval()
    native.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(native(x), model(x), rtol=0, atol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(x)
        loss = F.l1_loss(output.float(), torch.rand_like(x))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if arm not in {"control", "identity"}:
        assert getattr(model, model.scales[-1]).output.weight.grad.norm() > 0


def test_complete_block_replacement_not_an_extra_branch_and_no_false_equivalence():
    source = official().state_dict()
    control, joint = tiny("control"), tiny("joint")
    control.load_state_dict(source, strict=False)
    joint.load_state_dict(source, strict=False)
    assert hasattr(control.fre3, "channel_cross_agg")
    assert not hasattr(joint.fre3, "channel_cross_agg") and not hasattr(joint.fre3, "fft")
    assert not hasattr(joint.fre3, "frequency_refine")
    x = torch.rand(1, 3, 32, 40)
    with torch.no_grad():
        assert (control(x) - joint(x)).abs().max() > 1e-6


def test_fail_closed_on_rgb_incomplete_wrong_scope_and_wrong_arm():
    state = official().state_dict()
    with pytest.raises(RuntimeError, match="strict=False"):
        tiny("joint").load_state_dict(state)
    broken = state.copy()
    del broken["output.weight"]
    with pytest.raises(RuntimeError, match="complete official"):
        tiny("joint").load_state_dict(broken, strict=False)
    with pytest.raises(RuntimeError, match="Different wavelet"):
        tiny("joint").load_state_dict(tiny("independent").state_dict(), strict=False)
    with pytest.raises(RuntimeError, match="Different wavelet"):
        tiny("joint", "all").load_state_dict(tiny("joint").state_dict(), strict=False)
    broken = tiny("joint").state_dict()
    del broken["fre3.output.weight"]
    with pytest.raises(RuntimeError, match="Incomplete native"):
        tiny("joint").load_state_dict(broken, strict=False)
    from experiments.restoration_state.model import AdaIR as RGB
    with pytest.raises(RuntimeError, match="not RGB"):
        tiny("joint").load_state_dict(RGB(**KWARGS, task_dim=8, configuration="state_rgb").state_dict(), strict=False)


def test_matched_pairs_and_rng_stream():
    models, streams = {}, {}
    for arm in ARMS:
        torch.manual_seed(42)
        models[arm] = tiny(arm)
        streams[arm] = torch.rand(5)
    for arm in ARMS:
        torch.testing.assert_close(streams[arm], streams["control"], rtol=0, atol=0)
    for left, right in [("packed_conv", "wavelet_conv"), ("independent", "joint")]:
        a, b = models[left].fre3.state_dict(), models[right].fre3.state_dict()
        assert a.keys() == b.keys()
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_conditions_feedback_and_interventions_are_functional():
    low = torch.randn(2, 8, 7, 9, requires_grad=True)
    high = torch.randn(2, 3, 8, 7, 9, requires_grad=True)
    independent, joint = WaveletAFLB(16, "independent", width=8), WaveletAFLB(16, "joint", width=8)
    joint.load_state_dict(independent.state_dict())
    for module in [independent, joint]:
        dl, dh, coefficients = module.subband_updates(low, high)
        dependency = torch.autograd.grad(dh.square().mean(), low, retain_graph=True, allow_unused=True)[0]
        if module.mode == "independent":
            assert dependency is None
        else:
            assert dependency is not None and dependency.norm() > 0
        assert coefficients.min() >= -.125 and coefficients.max() <= .375
        normal = module.subband_updates(low, high)
        shifted = module.subband_updates(low, high, "shift_low")
        if module.mode == "independent":
            torch.testing.assert_close(normal[1], shifted[1], rtol=0, atol=0)
        else:
            assert (normal[1] - shifted[1]).abs().max() > 1e-7
            no_feedback = module.subband_updates(low, high, "zero_feedback")
            torch.testing.assert_close(normal[1], no_feedback[1], rtol=0, atol=0)
            assert (normal[0] - no_feedback[0]).abs().max() > 1e-7
    model = tiny("joint")
    assert model.fre3.intervention == "normal"
    with pytest.raises(ValueError):
        with model.intervene("zero_update"):
            assert model.fre3.intervention == "zero_update"
            raise ValueError("test restoration")
    assert model.fre3.intervention == "normal"


def test_output_zero_is_not_a_dead_double_zero_gate():
    module = WaveletAFLB(16, "joint", width=8)
    x = torch.randn(2, 16, 8, 10)
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3)
    for step in range(2):
        optimizer.zero_grad()
        loss = (module(None, x) - .5 * x).square().mean()
        loss.backward()
        assert module.output.weight.grad.norm() > 0
        if step:
            assert module.aggregate.weight.grad.norm() > 0
            assert module.coefficients[-1].weight.grad.norm() > 0
        optimizer.step()


def test_actual_trainer_groups_metadata_and_l1_only(monkeypatch):
    import train_experiment
    from experiments.official_msfn import train as parent
    from experiments.aflb_wavelet.train import WaveletExperiment
    source = official().state_dict()
    monkeypatch.setattr(parent, "FrequencyAdaIR", lambda **kw: FixedAdaIR(**KWARGS, task_dim=8, configuration="original"))
    monkeypatch.setattr(parent, "load_model_weights", lambda p: source)
    monkeypatch.setattr(train_experiment, "load_model_weights", lambda p: source)
    monkeypatch.setattr(train_experiment, "build_model", lambda *a, **kw: tiny("joint"))
    defaults = train_experiment.build_parser().parse_args([])
    names = dict(learning_rate="lr", new_module_learning_rate="new_module_lr", max_epochs="epochs",
                 cart_backbone_learning_rate="cart_backbone_lr")
    kwargs = {}
    for name, parameter in inspect.signature(train_experiment.AdaIRExperiment.__init__).parameters.items():
        if name != "self" and hasattr(defaults, names.get(name, name)):
            kwargs[name] = getattr(defaults, names.get(name, name))
        elif name != "self" and parameter.default is inspect.Parameter.empty:
            raise AssertionError(name)
    kwargs.update(model_variant="cart_ablation_wavelet_fre3_joint", init_backbone=Path("official.ckpt"),
        reference_backbone=Path("official.ckpt"), cart_backbone_scope="decoder_latent",
        cart_backbone_learning_rate=5e-7, learning_rate=1e-6, new_module_learning_rate=5e-5,
        cart_train_scope="frequency", max_epochs=15)
    experiment = WaveletExperiment(**kwargs)
    optimizer = experiment.configure_optimizers()["optimizer"]
    groups = {g["name"]: g for g in optimizer.param_groups}
    params = dict(experiment.net.named_parameters())
    assert {id(p) for p in groups["new_modules"]["params"]} == {
        id(p) for name, p in params.items() if name.startswith("fre3.")}
    assert not params["patch_embed.proj.weight"].requires_grad
    assert params["latent.0.attn.qkv.weight"].requires_grad
    assert all(not p.requires_grad for p in experiment._reference_net.parameters())
    assert not any(k.startswith("_reference_net") for k in experiment.state_dict())
    assert experiment.hparams_initial["aflb_scope"] == "fre3"
    assert experiment.hparams_initial["loss"] == "final_L1_only"
    monkeypatch.setattr(experiment, "log", lambda *a, **kw: None)
    x, y = torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16)
    torch.testing.assert_close(experiment.training_step((None, x, y), 0), F.l1_loss(experiment.net(x), y))


def test_serial_queue_dry_run_resume_and_incremental_reports(monkeypatch, tmp_path):
    from experiments.aflb_wavelet import run
    source = tmp_path / "official.ckpt"
    source.touch()
    args = run.parser().parse_args(["--init-official", str(source), "--output-root", str(tmp_path / "out"),
        "--tasks", "denoise", "derain", "--audit-max-per-task", "0"])
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "configuration", lambda *a: {"version": 1})
    monkeypatch.setattr(run.existing, "ensure_gpu_idle", lambda: None)
    states = {arm: ("resume" if arm == "control" else "new") for arm in ARMS}
    monkeypatch.setattr(run, "training_status", lambda a, j: states[j["arm"]])
    monkeypatch.setattr(run, "validation_best", lambda j: None)
    monkeypatch.setattr(run, "best_checkpoint", lambda j: tmp_path / f"{j['arm']}.ckpt")
    done, calls = set(), []
    def read(folder, parsed, dataset):
        if (parsed.model_variant, dataset[0]) in done:
            return [dict(dataset=dataset[0], input="/scene/one.png", psnr=30., ssim=.9)]
        return None
    monkeypatch.setattr(run.existing.common, "read_piece", read)
    def execute(command, **kw):
        calls.append(command)
        value = lambda key: command[command.index(key) + 1]
        if command[2].endswith(".train"):
            states[value("--model-variant").removeprefix("cart_ablation_wavelet_fre3_")] = "complete"
        else:
            assert command[2] == "experiments.aflb_wavelet.evaluate" and "--save-images" in command
            done.add((value("--model-variant"), value("--result-name").split("--", 1)[1]))
    monkeypatch.setattr(run.subprocess, "run", execute)
    run.run(args)
    assert len(calls) == 6 + 7 * 4
    assert "--resume" in calls[0]
    assert all(c[2] == "experiments.aflb_wavelet.train" for c in calls[:6])
    output = tmp_path / "out/aflb-wavelet-v1-fre3-b2"
    choices = json.loads((output / "selection.json").read_text())["choices"]
    assert all(c["selected"]["model"] == "official" for c in choices)
    calls.clear()
    run.run(args)
    assert not calls
    args.output_root = tmp_path / "dry"
    args.dry_run = True
    run.run(args)
    assert not args.output_root.exists()


def test_recipe_and_scope_are_explicit():
    from experiments.aflb_wavelet import run
    args = run.parser().parse_args([])
    job = dict(arm="joint", run_name="test")
    command = run.train_command(args, job)
    value = lambda key: command[command.index(key) + 1]
    assert value("--model-variant") == "cart_ablation_wavelet_fre3_joint"
    assert value("--sampling-strategy") == "original_profile"
    assert value("--batch-size") == "2" and value("--accumulate-grad-batches") == "4"
    assert value("--samples-per-epoch") == "3072" and value("--warmup-updates") == "384"
    args.scales = "all"
    assert run.variant(args, job) == "cart_ablation_wavelet_all_joint"


def test_native_png_evaluator_resume(monkeypatch, tmp_path):
    import sys
    import numpy as np
    from PIL import Image
    import evaluate_experiment as evaluator
    from experiments.aflb_wavelet import evaluate, run
    from experiments.aflb_wavelet.runtime import setup
    setup()
    for field in ("input", "target"):
        directory = tmp_path / "data/derain/Rain100L" / field
        directory.mkdir(parents=True)
        Image.fromarray(np.full((32, 40, 3), 100, dtype=np.uint8)).save(directory / "one.png")
    checkpoint = tmp_path / "joint.ckpt"
    model = tiny("joint").eval()
    torch.save(dict(hyper_parameters={"model_variant": "cart_ablation_wavelet_fre3_joint"},
        state_dict={"net." + k: v for k, v in model.state_dict().items()}), checkpoint)
    monkeypatch.setattr(evaluator, "build_model", lambda *a, **kw: tiny("joint"))
    cli = ["--ckpt", str(checkpoint), "--model-variant", "cart_ablation_wavelet_fre3_joint",
        "--data-root", str(tmp_path / "data"), "--output-root", str(tmp_path / "out"),
        "--result-name", "native", "--tasks", "derain", "--cpu", "--save-images", "--resume-evaluation"]
    monkeypatch.setattr(sys, "argv", ["evaluate", *cli])
    evaluate.main()
    parsed = evaluator.build_parser().parse_args(cli)
    folder = parsed.output_root / parsed.model_variant / "native"
    rows = run.existing.common.read_piece(folder, parsed, run.existing.common.DATASETS[4])
    assert len(rows) == 1 and Path(rows[0]["restored"]).is_file()
    evaluate.main()
    assert "aflb_wavelet_source_sha256" in json.loads((folder / "evaluation_manifest.json").read_text())


def test_lightning_native_optimizer_scheduler_and_checkpoint_resume(monkeypatch, tmp_path):
    import lightning.pytorch as pl
    import train_experiment as shared
    from torch.utils.data import DataLoader
    from test_official_msfn import experiment_kwargs, original
    from experiments.aflb_wavelet.train import WaveletExperiment
    kwargs = experiment_kwargs(monkeypatch, epochs=3, updates_per_epoch=2, warmup_updates=2)
    kwargs["model_variant"] = "cart_ablation_wavelet_fre3_joint"
    source = original().state_dict()
    def build(*a, **kw):
        model = tiny("joint")
        model.load_state_dict(source, strict=False)
        return model
    monkeypatch.setattr(shared, "build_model", build)
    generator = torch.Generator().manual_seed(91)
    samples = [((f"synthetic{task}", task), torch.rand(3, 16, 16, generator=generator),
                torch.rand(3, 16, 16, generator=generator)) for task in range(7)]
    trainloader, valloader = DataLoader(samples[2:4], batch_size=1), DataLoader(samples, batch_size=1)
    directory = tmp_path / "checkpoints"
    def callbacks(resume=False):
        return shared.make_checkpoint_callbacks(directory, model_variant=kwargs["model_variant"],
            validation_fraction=.1, policy="compact", resume=resume)
    options = dict(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
                   enable_model_summary=False, num_sanity_val_steps=0, log_every_n_steps=1)
    logger = pl.loggers.CSVLogger(str(tmp_path), name="logs")
    first = pl.Trainer(max_epochs=1, callbacks=callbacks(), **{**options, "logger": logger})
    first.fit(WaveletExperiment(**kwargs), train_dataloaders=trainloader, val_dataloaders=valloader)
    last = directory / "last.ckpt"
    payload = torch.load(last, map_location="cpu", weights_only=False)
    assert payload["hyper_parameters"]["aflb_scope"] == "fre3"
    second = pl.Trainer(max_epochs=2, callbacks=callbacks(True), **options)
    experiment = WaveletExperiment(**kwargs)
    second.fit(experiment, train_dataloaders=trainloader, val_dataloaders=valloader,
               ckpt_path=last, weights_only=False)
    assert second.global_step == 4 and second.lr_scheduler_configs[0].scheduler.last_epoch == 4
    parameter = experiment.net.fre3.output.weight
    assert int(second.optimizers[0].state[parameter]["step"]) == 4
    assert len(list(directory.glob("*.ckpt"))) == 2
    assert experiment.hparams_initial["aflb_arm"] == "joint"


def test_cpu_intervention_audit_and_verified_completion(monkeypatch, tmp_path):
    import sys
    import experiments.aflb_wavelet.audit as audit
    import experiments.official_msfn.data as data_module
    model = tiny("joint").eval()
    checkpoint = tmp_path / "joint.ckpt"
    torch.save(dict(hyper_parameters={"model_variant": "cart_ablation_wavelet_fre3_joint"},
        state_dict={"net." + k: v for k, v in model.state_dict().items()}), checkpoint)
    class Data:
        sample_ids = [dict(clean_id="a.png", de_type=0), dict(clean_id="rain-1.png", de_type=3)]
        def __getitem__(self, index):
            sample = self.sample_ids[index]
            image = torch.full((3, 16, 16), .4)
            return (sample["clean_id"], sample["de_type"]), image, image
    monkeypatch.setattr(data_module, "EpochDataset", lambda *a: Data())
    monkeypatch.setattr(audit, "build_model", lambda *a, **kw: tiny("joint"))
    output = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["audit", "--ckpt", str(checkpoint), "--output", str(output),
                                     "--max-per-task", "1", "--cpu"])
    audit.main()
    assert json.loads((output / "complete.json").read_text())["images"] == 2
    rows = list(csv.DictReader((output / "interventions.csv").open()))
    assert {r["metric"] for r in rows} == {"normal_minus_shift_low", "normal_minus_zero_feedback", "normal_minus_zero_update"}
    before = (output / "per_image.csv").stat().st_mtime_ns
    audit.main()
    assert (output / "per_image.csv").stat().st_mtime_ns == before
