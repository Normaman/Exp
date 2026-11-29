import csv
import json
from pathlib import Path

import pytest
import torch

from experiments.hog_module_study.model import AdaIR, ARMS
from experiments.hog_module_study.operators import HOGAttention, DynamicInteractionFFN, restore_order
from net.model_original import AdaIR as OriginalAdaIR
from net.model_frequency_expert_ablation import AdaIR as FrequencyAdaIR


def tiny(arm):
    return AdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
                 heads=[1, 1, 2, 4], task_dim=8, block_indices=(0,), configuration=f"hog_{arm}")


@pytest.mark.parametrize("arm", ARMS)
def test_original_migration_native_roundtrip_and_backward(arm):
    original = OriginalAdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
                            heads=[1, 1, 2, 4])
    model = tiny(arm)
    incompatible = model.load_state_dict(original.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert all(key.startswith(model.allowed_missing_from_original()) for key in incompatible.missing_keys)
    model.eval()
    image = torch.rand(2, 3, 32, 40)
    output = model(image)
    assert output.shape == image.shape and torch.isfinite(output).all()
    output.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    copy = tiny(arm).eval()
    copy.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(copy(image), output, rtol=0, atol=0)
    for level in (1, 2, 3):
        assert all(not p.requires_grad and p.grad is None for p in getattr(model, f"fre{level}").band_cutoff.parameters())
    if arm in {"attention", "both"}:
        assert isinstance(model.decoder_level3[0].attn, HOGAttention)
        assert model.decoder_level3[0].attn.bin_proj.weight.grad.norm() > 0
    if arm in {"diff", "both"}:
        assert isinstance(model.decoder_level3[0].ffn, DynamicInteractionFFN)
        assert model.decoder_level3[0].ffn.dense.weight.grad.norm() > 0


def test_baseline_equals_fixed_bands_and_single_combined_initialization_matches():
    kwargs = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 1, 2, 4], task_dim=8)
    original = OriginalAdaIR(**{k: v for k, v in kwargs.items() if k != "task_dim"})
    fixed = FrequencyAdaIR(**kwargs, configuration="frequency_fixed").eval()
    fixed.load_state_dict(original.state_dict(), strict=False)
    baseline = tiny("baseline").eval()
    baseline.load_state_dict(original.state_dict(), strict=False)
    image = torch.rand(1, 3, 40, 48)
    with torch.no_grad():
        torch.testing.assert_close(fixed(image), baseline(image), rtol=0, atol=0)
    models = {}
    for arm in ARMS:
        torch.manual_seed(711)
        models[arm] = tiny(arm)
    for kind, arm in (("attn", "attention"), ("ffn", "diff")):
        a = getattr(models[arm].decoder_level3[0], kind).state_dict()
        b = getattr(models["both"].decoder_level3[0], kind).state_dict()
        assert a.keys() == b.keys()
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    # No operator construction changes the global RNG stream of later code.
    for arm in ARMS:
        torch.manual_seed(711)
        tiny(arm)
        value = torch.rand(5)
        if arm == "baseline":
            expected = value
        else:
            torch.testing.assert_close(value, expected, rtol=0, atol=0)


def test_projection_mapping_and_corruption_fail_closed():
    original = OriginalAdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
                            heads=[1, 1, 2, 4])
    state = original.state_dict()
    model = tiny("both")
    model.load_state_dict(state, strict=False)
    prefix = "decoder_level3.0.attn."
    q, k, v = state[prefix + "qkv.weight"].chunk(3)
    torch.testing.assert_close(model.state_dict()[prefix + "qkv.weight"], torch.cat((q, k, q, k, v)))
    old = state["decoder_level3.0.ffn.project_in.weight"]
    new = model.state_dict()["decoder_level3.0.ffn.project_in.weight"]
    before, after = old.shape[0] // 2, new.shape[0] // 2
    torch.testing.assert_close(new[:before], old[:before])
    torch.testing.assert_close(new[after:after + before], old[before:])
    broken = state.copy()
    del broken[prefix + "qkv.weight"]
    with pytest.raises(RuntimeError, match="Incomplete original"):
        model.load_state_dict(broken, strict=False)
    with pytest.raises(RuntimeError, match="different HOG ablation arm"):
        tiny("diff").load_state_dict(model.state_dict(), strict=True)
    learned = state.copy()
    learned["fre2.band_cutoff.2.bias"] = torch.ones(2)
    with pytest.raises(RuntimeError, match="cannot load a learned cutoff"):
        model.load_state_dict(learned, strict=False)


@pytest.mark.parametrize("shape", [(7, 11), (8, 8), (9, 16)])
def test_padding_inverse_permutation_and_flat_image_amp(shape):
    operator = HOGAttention(8, 2)
    x = torch.zeros(2, 8, *shape, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = operator(x)
        loss = output.float().square().mean()
    loss.backward()
    assert output.shape == x.shape
    assert torch.isfinite(output).all() and torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in operator.parameters() if p.grad is not None)
    patches, info = operator.patches(torch.randn_like(x))
    indices = torch.rand_like(patches).argsort(dim=-1)
    torch.testing.assert_close(restore_order(patches.gather(-1, indices), indices), patches, rtol=0, atol=0)
    torch.testing.assert_close(operator.patches(operator.unpatches(patches, info))[0], patches)
    # Sorting + cropping must not silently discard pixels of partial patches.
    torch.nn.init.zeros_(operator.bin_proj.weight)
    source = torch.randn_like(x)
    sorted_source, patch_indices, shape_info = operator.local_hog(source[:, :4])
    local_patches, _ = operator.patches(sorted_source)
    restored = operator.unpatches(restore_order(local_patches, patch_indices), shape_info)
    torch.testing.assert_close(restored, source[:, :4], rtol=0, atol=0)


@pytest.mark.parametrize("dim", [8, 48, 96, 192, 384])
def test_diff_divisibility_and_shape(dim):
    operator = DynamicInteractionFFN(dim)
    assert operator.hidden % 4 == 0
    image = torch.randn(1, dim, 5, 7, requires_grad=True)
    output = operator(image)
    assert output.shape == image.shape
    output.square().mean().backward()
    assert torch.isfinite(image.grad).all()


@pytest.mark.parametrize("arm", ARMS)
def test_trainability_optimizer_and_l1_integration(monkeypatch, arm):
    from experiment_helpers import make_experiment
    import train_experiment
    parameters = dict(make_experiment(monkeypatch, "decoder_latent").hparams)
    parameters.update(model_variant=f"cart_ablation_hog_{arm}", cart_task_weight=0., cart_balance_weight=0.)
    monkeypatch.setattr(train_experiment, "build_model", lambda *a, **kw: tiny(arm))
    experiment = train_experiment.AdaIRExperiment(**parameters)
    groups = experiment.configure_optimizers()["optimizer"].param_groups
    assert [group["initial_lr"] for group in groups] == [5e-6, 1e-5, 2e-6]
    new_ids = {id(p) for p in groups[1]["params"]}
    for name, parameter in experiment.net.named_parameters():
        if name.startswith(tuple(experiment.net.replacements)):
            assert parameter.requires_grad and id(parameter) in new_ids
        if name.startswith(("encoder_level", "patch_embed", "down1_2", "down2_3")):
            assert not parameter.requires_grad
        if ".band_cutoff." in name:
            assert not parameter.requires_grad
    logged = {}
    monkeypatch.setattr(experiment, "log", lambda k, v, **kw: logged.update({k: v}))
    monkeypatch.setattr(experiment, "log_dict", lambda d, **kw: logged.update(d))
    batch = ((["a", "b"], torch.tensor([0, 3])), torch.rand(2, 3, 32, 40), torch.rand(2, 3, 32, 40))
    loss = experiment.training_step(batch, 0)
    torch.testing.assert_close(loss, logged["cart_reconstruction_loss"], rtol=0, atol=0)
    loss.backward()
    assert experiment.net.latent[0].attn.qkv.weight.grad.norm() > 0


def test_runtime_does_not_edit_shared_files_and_factory_registration(monkeypatch):
    from utils import model_factory
    from experiments.hog_module_study.runtime import register, VARIANTS
    from utils.evaluation_progress import file_digest
    paths = [Path("train_experiment.py"), Path("evaluate_experiment.py"), Path("utils/model_factory.py")]
    before = [file_digest(p) for p in paths]
    monkeypatch.setattr(model_factory, "MODEL_MODULES", model_factory.MODEL_MODULES.copy())
    # Runtime holds the same dict object imported by factory; isolate it for this test.
    from experiments.hog_module_study import runtime
    monkeypatch.setattr(runtime, "MODEL_MODULES", model_factory.MODEL_MODULES)
    register()
    for variant in VARIANTS.values():
        assert variant in model_factory.MODEL_MODULES
    assert [file_digest(p) for p in paths] == before


def test_training_commands_are_matched_and_resume_is_exclusive(tmp_path):
    from experiments.hog_module_study.run import parser, training_command, expected_hparams
    args = parser().parse_args([])
    for arm in ARMS:
        job = dict(arm=arm, run_name=arm)
        command = training_command(tmp_path, args, job, False)
        assert command[:3][1:] == ["-m", "experiments.hog_module_study.train"]
        assert command[command.index("--model-variant") + 1] == f"cart_ablation_hog_{arm}"
        assert "--init-backbone" in command and "--resume" not in command
        resumed = training_command(tmp_path, args, job, True)
        assert "--resume" in resumed and "--init-backbone" not in resumed
        assert expected_hparams(args, arm)["cart_backbone_scope"] == "decoder_latent"


def test_suite_mocked_all_jobs_dataset_order_and_no_rerun(monkeypatch, tmp_path):
    from experiments.hog_module_study import run as suite
    from scripts import run_frequency_validation_suite as previous
    import evaluate_experiment
    states = {arm: "new" for arm in ARMS}
    calls, evaluations = [], set()
    args = suite.parser().parse_args(["--output-root", str(tmp_path / "results")])
    monkeypatch.setattr(suite, "configuration", lambda *a: {"stable": 1})
    monkeypatch.setattr(suite, "status", lambda root, args, job: states[job["arm"]])
    monkeypatch.setattr(suite, "best_checkpoint", lambda root, job: tmp_path / (job["arm"] + ".ckpt"))
    monkeypatch.setattr(suite, "reports", lambda *a: None)
    monkeypatch.setattr(evaluate_experiment, "image_paths", lambda *a: [Path("test.png")])
    monkeypatch.setattr(evaluate_experiment, "find_target", lambda *a: Path("target.png"))
    def ready(parsed, variant, dataset):
        return (variant, dataset[0]) in evaluations
    monkeypatch.setattr(previous, "evaluation_ready", ready)
    def fake_run(command, **kwargs):
        calls.append(command)
        if command[2] == "experiments.hog_module_study.train":
            variant = command[command.index("--model-variant") + 1]
            states[variant.removeprefix("cart_ablation_hog_")] = "complete"
        else:
            variant = command[command.index("--model-variant") + 1]
            name = command[command.index("--result-name") + 1].split("--", 1)[1]
            evaluations.add((variant, name))
    monkeypatch.setattr(suite.subprocess, "run", fake_run)
    # parser accepts the runtime-only choices without modifying the actual factory.
    monkeypatch.setattr(evaluate_experiment, "MODEL_MODULES", {
        **evaluate_experiment.MODEL_MODULES, **{f"cart_ablation_hog_{a}": "unused" for a in ARMS}})
    suite.run(tmp_path, args)
    assert len(calls) == 4 + 5 * 7
    assert len(evaluations) == 35
    assert calls[4][calls[4].index("--tasks") + 1] == "enhance"
    assert (tmp_path / "results/hog-replace-v1/suite_complete.json").is_file()
    suite.run(tmp_path, args)
    assert len(calls) == 39
    dry = suite.parser().parse_args(["--output-root", str(tmp_path / "dry"), "--dry-run"])
    suite.run(tmp_path, dry)
    assert not (tmp_path / "dry").exists() and len(calls) == 39


def test_partial_epoch_is_preserved_and_completed_budget_checked(tmp_path):
    import yaml
    from experiments.hog_module_study.run import parser, choose_job, run_name, status, expected_hparams
    args = parser().parse_args([])
    name = run_name(args, "baseline")
    logs = tmp_path / "experiment_logs" / name
    logs.mkdir(parents=True)
    assert choose_job(tmp_path, args, "baseline")["run_name"].endswith("-retry1")
    job = dict(arm="baseline", run_name=name)
    ckpts = tmp_path / "experiment_checkpoints" / name
    ckpts.mkdir(parents=True)
    (ckpts / "last.ckpt").touch()
    version = logs / "version_0"
    version.mkdir()
    params = expected_hparams(args, "baseline")
    params.update(init_backbone="ckpt/adair5d.ckpt", reference_backbone="ckpt/adair5d.ckpt")
    (version / "hparams.yaml").write_text(yaml.safe_dump(params))
    assert status(tmp_path, args, job) == "resume"
    (ckpts / "best-macro-000-0.1.ckpt").touch()
    marker = dict(status="complete", completed_epochs=15, requested_epochs=15, global_step=5760,
                  checkpoint_policy="compact")
    (ckpts / "training_complete.json").write_text(json.dumps(marker))
    assert status(tmp_path, args, job) == "complete"
    marker["global_step"] = 1
    (ckpts / "training_complete.json").write_text(json.dumps(marker))
    with pytest.raises(RuntimeError, match="budget/policy"):
        status(tmp_path, args, job)


def test_new_sources_are_fingerprinted_without_changing_old_base(monkeypatch):
    from experiments.hog_module_study.runtime import install_evaluation_provenance
    from utils import evaluation_progress
    monkeypatch.setattr(evaluation_progress, "evaluation_protocol", lambda *a: {"source_sha256": "old-base"})
    install_evaluation_provenance()
    first = evaluation_progress.evaluation_protocol(None, "test")
    install_evaluation_provenance()
    assert evaluation_progress.evaluation_protocol(None, "test") == first
    original_digest = evaluation_progress.file_digest
    monkeypatch.setattr(evaluation_progress, "file_digest",
                        lambda p: "changed" if p.name == "operators.py" else original_digest(p))
    second = evaluation_progress.evaluation_protocol(None, "test")
    assert first["source_sha256"] == second["source_sha256"] == "old-base"
    assert first["hog_module_source_sha256"] != second["hog_module_source_sha256"]


def test_reports_use_completed_datasets_and_correct_factorial_macro(tmp_path):
    from experiments.hog_module_study.run import reports
    from scripts.run_frequency_validation_suite import DATASETS
    models = [dict(id=arm, variant=f"cart_ablation_hog_{arm}") for arm in ARMS]
    values = dict(baseline=30., attention=30.1, diff=30.2, both=30.4)
    for model in models:
        for dataset in DATASETS:
            directory = tmp_path / "evaluations" / model["variant"] / f"{model['id']}--{dataset[0]}"
            directory.mkdir(parents=True)
            (directory / "summary_metrics.csv").write_text(
                f"dataset,num_images,psnr,ssim\n{dataset[0]},10,{values[model['id']]},0.9\n")
            # Missing deblur intentionally: no incomplete five-family macro.
            if dataset[0] != "deblur_gopro":
                (directory / "evaluation_complete.json").write_text("{}")
    reports(tmp_path, tmp_path, [], models)
    with (tmp_path / "test_metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert not any(row["dataset"] == "five_family_macro" for row in rows)
    assert any(row["dataset"] == "denoise_family" for row in rows)
    for model in models:
        directory = tmp_path / "evaluations" / model["variant"] / f"{model['id']}--deblur_gopro"
        (directory / "evaluation_complete.json").write_text("{}")
    reports(tmp_path, tmp_path, [], models)
    with (tmp_path / "comparisons.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    interaction = next(row for row in rows if row["comparison"] == "factorial_interaction"
                       and row["dataset"] == "five_family_macro")
    assert float(interaction["psnr_delta"]) == pytest.approx(.1)
