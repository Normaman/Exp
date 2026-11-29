import csv
from pathlib import Path

import pytest
import torch

from experiments.restoration_state.model import AdaIR, ARMS, analysis, synthesis
from experiments.restoration_state.objective import objective, remaining_target, stage_metrics
from net.model_original import AdaIR as Original


KWARGS = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 1, 2, 4])


def tiny(arm):
    return AdaIR(**KWARGS, task_dim=8, configuration=f"state_{arm}")


@pytest.mark.parametrize("basis", ["haar", "rgb"])
@pytest.mark.parametrize("shape", [(6, 8), (7, 9)])
def test_transform_invertible_signed_and_differentiable(basis, shape):
    x = torch.randn(2, 3, *shape, requires_grad=True)
    out = synthesis(analysis(x, basis), shape, basis)
    torch.testing.assert_close(out, x)
    out.square().mean().backward()
    torch.testing.assert_close(x.grad, 2 * x.detach() / x.numel())
    if not any(n % 2 for n in shape):
        torch.testing.assert_close(analysis(x, basis).square().sum(), x.square().sum())


@pytest.mark.parametrize("arm", ARMS)
def test_initial_equivalence_original_migration_native_resume_and_amp_backward(arm):
    original = Original(**KWARGS).state_dict()
    baseline = tiny("baseline").eval()
    baseline.load_state_dict(original, strict=False)
    torch.manual_seed(81)
    model = tiny(arm).eval()
    report = model.load_state_dict(original, strict=False)
    assert not report.unexpected_keys
    assert all(key.startswith(model.allowed_missing_from_original()) for key in report.missing_keys)
    x = torch.rand(2, 3, 32, 40)
    with torch.no_grad():
        torch.testing.assert_close(model(x), baseline(x), rtol=0, atol=0)
    replica = tiny(arm).eval()
    replica.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(replica(x), model(x), rtol=0, atol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output, stages = model.forward_with_stages(x)
        loss, _ = objective(output, stages, torch.rand_like(x), arm)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if arm != "baseline":
        assert all(head.layers[-1].weight.grad.norm() > 0 for head in model.state_updates)
        assert model.state_proposals[0].weight.grad.norm() > 0
    assert model.latest_stages is None


def test_new_parameter_counts_initial_weights_and_rng_are_matched():
    models, rng = {}, {}
    for arm in ARMS:
        torch.manual_seed(172)
        models[arm] = tiny(arm)
        rng[arm] = torch.rand(4)
    assert len({sum(p.numel() for p in m.parameters()) for a, m in models.items() if a != "baseline"}) == 1
    for arm in ARMS:
        torch.testing.assert_close(rng[arm], rng["baseline"], rtol=0, atol=0)
    reference = models["demand"].state_dict()
    for arm in ARMS[1:]:
        for key, value in models[arm].state_dict().items():
            if key != "_state_study_arm":
                torch.testing.assert_close(value, reference[key], rtol=0, atol=0)


def test_corrupt_checkpoints_and_wrong_arm_are_rejected():
    state = Original(**KWARGS).state_dict()
    del state["output.weight"]
    with pytest.raises(RuntimeError, match="Incomplete backbone"):
        tiny("demand").load_state_dict(state, strict=False)
    state = tiny("band").state_dict()
    with pytest.raises(RuntimeError, match="different restoration-state arm"):
        tiny("demand").load_state_dict(state)
    del state["_state_study_arm"]
    with pytest.raises(RuntimeError, match="missing its arm marker"):
        tiny("band").load_state_dict(state, strict=False)


def test_supervised_target_detaches_previous_image_and_correction_changes_output():
    before = torch.rand(1, 3, 8, 10, requires_grad=True)
    truth = torch.rand_like(before)
    assert not remaining_target(before, truth).requires_grad
    correction = (truth - before.detach()).requires_grad_()
    stages = [dict(before=before, correction=correction, after=before + correction)] * 3
    loss, metrics = objective(before + correction, stages, truth, "demand")
    assert metrics["state_correction_l1"].abs() < 1e-7
    values = stage_metrics(stages, truth)
    torch.testing.assert_close(values["stage1_update_mse_gain"],
                               (truth-before).square().mean((1, 2, 3)))
    assert values["stage1_ll_cosine"].item() == pytest.approx(1.)
    model = tiny("demand").eval()
    image = torch.rand(1, 3, 32, 40)
    output = model(image)
    with torch.no_grad():
        model.state_updates[-1].layers[-1].bias[0] = .2  # red LL is +.1 in pixels
    changed = model(image) - output
    torch.testing.assert_close(changed[:, 0], torch.full_like(changed[:, 0], .1))
    torch.testing.assert_close(changed[:, 1:], torch.zeros_like(changed[:, 1:]))


def test_feedback_intervention_is_functional_and_no_feedback_control_matches_zero():
    torch.manual_seed(10)
    model = tiny("demand").eval()
    with torch.no_grad():
        for head in model.state_updates:
            torch.nn.init.normal_(head.layers[-1].weight, std=.02)
        for head in model.state_feedback:
            torch.nn.init.normal_(head.weight, std=.02)
    image = torch.rand(1, 3, 32, 40)
    normal = model.forward_with_stages(image)[0]
    zero = model.forward_with_stages(image, "zero")[0]
    shifted = model.forward_with_stages(image, "spatial_shift")[0]
    assert (normal-zero).abs().max() > 1e-7
    assert (normal-shifted).abs().max() > 1e-7
    # Transfer weights for this controlled test only; production loading forbids
    # relabeling arms by requiring an explicit matching checkpoint marker.
    control = tiny("no_feedback").eval()
    state = model.state_dict()
    state["_state_study_arm"] = control._state_study_arm
    control.load_state_dict(state)
    torch.testing.assert_close(control(image), zero, rtol=0, atol=0)


@pytest.mark.parametrize("arm", ["baseline", "rgb", "demand", "no_aux"])
def test_trainer_loss_trainability_optimizer_and_stage_validation(monkeypatch, arm):
    import train_experiment
    from experiment_helpers import make_experiment
    from experiments.restoration_state.train import StateExperiment
    parameters = dict(make_experiment(monkeypatch, "decoder_latent").hparams)
    parameters.update(model_variant=f"cart_ablation_state_{arm}", cart_task_weight=0.,
                      cart_balance_weight=0., new_module_learning_rate=1e-4)
    monkeypatch.setattr(train_experiment, "build_model", lambda *a, **kw: tiny(arm))
    experiment = StateExperiment(**parameters)
    groups = experiment.configure_optimizers()["optimizer"].param_groups
    assert [g["initial_lr"] for g in groups] == [5e-6, 1e-4, 2e-6]
    for name, parameter in experiment.net.named_parameters():
        if name.startswith("state_"):
            assert parameter.requires_grad and any(parameter is p for p in groups[1]["params"])
        if name.startswith(("encoder_level", "patch_embed", "down1_2", "down2_3")):
            assert not parameter.requires_grad
    logged = {}
    monkeypatch.setattr(experiment, "log", lambda k, v, **kw: logged.update({k: v}))
    monkeypatch.setattr(experiment, "log_dict", lambda d, **kw: logged.update(d))
    batch = ((["a", "b"], torch.tensor([0, 3])), torch.rand(2, 3, 32, 40), torch.rand(2, 3, 32, 40))
    loss = experiment.training_step(batch, 0)
    loss.backward()
    assert torch.isfinite(loss)
    assert experiment.net.latent[0].attn.qkv.weight.grad.norm() > 0
    if arm == "no_aux":
        assert logged["state_weighted_correction_l1"] == 0
    # Actual parent validation path and its selection statistics are retained.
    experiment.eval()
    experiment.on_validation_epoch_start()
    with torch.no_grad():
        experiment.validation_step(batch, 0)
    assert experiment._validation_stats[0]["count"] == 1
    assert experiment.net.latest_stages is None and not experiment.net.capture_stages
    if arm != "baseline":
        assert "val_state_stage1_ll_cosine_derain" in logged


def test_offline_suite_serial_resume_and_dry_run(monkeypatch, tmp_path):
    from experiments.restoration_state import run as suite
    from scripts import run_frequency_validation_suite as common
    import evaluate_experiment
    states = {arm: "new" for arm in ARMS}
    calls, evaluations = [], set()
    args = suite.parser().parse_args(["--output-root", str(tmp_path / "results")])
    monkeypatch.setattr(suite, "configuration", lambda *a: {"version": 1})
    monkeypatch.setattr(suite, "status", lambda root, args, job: states[job["arm"]])
    monkeypatch.setattr(suite, "best_checkpoint", lambda root, job: tmp_path / (job["arm"] + ".ckpt"))
    monkeypatch.setattr(suite, "reports", lambda *a: None)
    monkeypatch.setattr(evaluate_experiment, "image_paths", lambda *a: [Path("input.png")])
    monkeypatch.setattr(evaluate_experiment, "find_target", lambda *a: Path("target.png"))
    monkeypatch.setattr(common, "evaluation_ready", lambda parsed, variant, dataset: (variant, dataset[0]) in evaluations)
    def fake_run(command, **kwargs):
        calls.append(command)
        module = command[2]
        if module.endswith(".train"):
            variant = command[command.index("--model-variant") + 1]
            states[variant.removeprefix("cart_ablation_state_")] = "complete"
        elif module.endswith(".evaluate"):
            variant = command[command.index("--model-variant") + 1]
            dataset = command[command.index("--result-name") + 1].split("--")[1]
            evaluations.add((variant, dataset))
    monkeypatch.setattr(suite.subprocess, "run", fake_run)
    monkeypatch.setattr(evaluate_experiment, "MODEL_MODULES", {
        **evaluate_experiment.MODEL_MODULES, **{v: "unused" for v in suite.VARIANTS.values()}})
    suite.run(tmp_path, args)
    assert len(calls) == 6 + 5 + 7 * 7
    assert (tmp_path / "results" / suite.DEFAULT_TAG / "suite_complete.json").is_file()
    assert len(evaluations) == 49
    suite.run(tmp_path, args)  # audits themselves verify and resume their saved rows
    assert len(calls) == 65
    dry = suite.parser().parse_args(["--output-root", str(tmp_path / "dry"), "--dry-run"])
    suite.run(tmp_path, dry)
    assert not (tmp_path / "dry").exists()
    for arm in ARMS:
        job = {"arm": arm, "run_name": arm}
        command = suite.training_command(tmp_path, args, job)
        assert "--init-backbone" in command and "--resume" not in command
        assert command[command.index("--batch-size") + 1] == "1"
        assert command[command.index("--accumulate-grad-batches") + 1] == "8"
        assert command[command.index("--validation-batch-size") + 1] == "1"
        assert command[command.index("--num-workers") + 1] == "2"
        assert command[command.index("--precision") + 1] == "16-mixed"
        resumed = suite.training_command(tmp_path, args, job, True)
        assert "--resume" in resumed and "--init-backbone" not in resumed


def test_audit_writes_verified_native_results_and_resumes_without_model(monkeypatch, tmp_path):
    import sys
    from experiments.restoration_state import audit
    from utils import dataset_utils, model_factory
    from evaluate_experiment import clean_state_dict
    checkpoint = tmp_path / "native.ckpt"
    model = tiny("demand").eval()
    torch.save({"hyper_parameters": {"model_variant": "cart_ablation_state_demand"},
                "state_dict": {"net." + k: v for k, v in model.state_dict().items()}}, checkpoint)
    assert clean_state_dict(torch.load(checkpoint, weights_only=False)).keys() == model.state_dict().keys()
    class Dataset:
        sample_ids = [{"de_type": 0, "clean_id": "scene1"}, {"de_type": 3, "clean_id": "scene2"}]
        def __getitem__(self, i):
            image = torch.rand(3, 32, 40, generator=torch.Generator().manual_seed(i))
            return (f"scene{i}", self.sample_ids[i]["de_type"]), image, image * .8
    monkeypatch.setattr(dataset_utils, "AdaIRTrainDataset", lambda args: Dataset())
    monkeypatch.setattr(dataset_utils, "validation_group_key", lambda sample: sample["clean_id"])
    monkeypatch.setattr(model_factory, "build_model", lambda *a, **kw: tiny("demand"))
    output = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["audit", "--ckpt", str(checkpoint), "--output", str(output),
                                    "--cpu", "--threads", "2", "--max-per-task", "1"])
    audit.main()
    with (output / "per_image.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 and all(float(row["normal_minus_zero"]) == 0 for row in rows)
    assert (output / "complete.json").is_file()
    monkeypatch.setattr(model_factory, "build_model", lambda *a, **kw: pytest.fail("Completed audit must not rerun"))
    audit.main()
    assert len(list(csv.DictReader((output / "per_image.csv").open()))) == 2


def test_lightning_full_optimizer_resume_on_synthetic_batch(monkeypatch, tmp_path):
    import lightning.pytorch as pl
    import train_experiment
    from torch.utils.data import DataLoader
    from experiment_helpers import make_experiment
    from experiments.restoration_state.train import StateExperiment
    parameters = dict(make_experiment(monkeypatch, "decoder_latent").hparams)
    parameters.update(model_variant="cart_ablation_state_demand", cart_task_weight=0.,
                      cart_balance_weight=0., new_module_learning_rate=1e-4)
    monkeypatch.setattr(train_experiment, "build_model", lambda *a, **kw: tiny("demand"))
    sample = (("synthetic", 0), torch.rand(3, 16, 16), torch.rand(3, 16, 16))
    loader = DataLoader([sample], batch_size=1)
    options = dict(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
                   enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
    first = pl.Trainer(max_epochs=1, **options)
    first.fit(StateExperiment(**parameters), train_dataloaders=loader)
    path = tmp_path / "unit.ckpt"
    first.save_checkpoint(path)
    second = pl.Trainer(max_epochs=2, **options)
    model = StateExperiment(**parameters)
    second.fit(model, train_dataloaders=loader, ckpt_path=path, weights_only=False)
    assert second.global_step == 2
    assert int(second.optimizers[0].state[model.net.state_updates[-1].layers[-1].weight]["step"]) == 2


@pytest.mark.parametrize("arm", ARMS)
def test_microbatch_split_preserves_mean_objective_and_accumulated_gradients(arm):
    """Batch 2 x 4 and batch 1 x 8 give the same mean-batch gradient in FP32.

    Two samples suffice to check additivity; stochastic GPU rounding is not
    asserted bit-identical. There must be no cross-sample normalization.
    """
    torch.manual_seed(51)
    model = tiny(arm).eval()
    assert not any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules())
    if arm != "baseline":
        with torch.no_grad():
            for head in model.state_updates:
                torch.nn.init.normal_(head.layers[-1].weight, std=.01)
            for head in model.state_feedback:
                torch.nn.init.normal_(head.weight, std=.01)
            model.state_carry.fill_(.1)
    image, clean = torch.rand(2, 3, 16, 24), torch.rand(2, 3, 16, 24)
    output, stages = model.forward_with_stages(image)
    loss, _ = objective(output, stages, clean, arm)
    loss.backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    split_loss = 0.
    for index in range(2):
        output, stages = model.forward_with_stages(image[index:index+1])
        part, _ = objective(output, stages, clean[index:index+1], arm)
        (part / 2).backward()
        split_loss += part.detach() / 2
    torch.testing.assert_close(loss.detach(), split_loss)
    for name, p in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(p.grad, gradients[name], atol=2e-6, rtol=2e-4)
