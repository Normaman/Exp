import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.context_spatial.model import AdaIR, TARGET
from experiments.context_spatial.operators import ContextSpatialAttention
from experiments.spatial_path_audit import (
    bootstrap_mean, capture_path, cosine, gradient_groups, intervention,
    parser, run, select_indices, shuffle_donors, task_gradients,
)
from net.model_original import Attention

torch.set_num_threads(2)


def layer(mode="context", bias=False):
    torch.manual_seed(71)
    result = ContextSpatialAttention(8, 1, bias, mode, condition_dim=4, window=4,
                                     window_batch=2).eval()
    with torch.no_grad():
        result.gamma.fill_(.3)
    return result


@torch.inference_mode()
@pytest.mark.parametrize("mode", ["local", "context"])
def test_bypass_is_original_channel_attention_without_parameter_mutation(mode):
    module = layer(mode)
    x, context = torch.randn(1, 8, 8, 12), torch.randn(1, 8, 4, 6)
    state = copy.deepcopy(module.state_dict())
    expected = Attention.forward(module, x)
    native = module(x, context)
    with intervention(module, "gamma_zero"):
        actual = module(x, context)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(module(x, context), native, atol=0, rtol=0)
    assert not torch.equal(native, expected)
    for key, tensor in module.state_dict().items():
        torch.testing.assert_close(tensor, state[key], atol=0, rtol=0)


@torch.inference_mode()
@pytest.mark.parametrize("mode", ["local", "context"])
def test_capture_is_exact_and_shuffling_same_condition_is_identity(mode):
    module = layer(mode, bias=True)
    x, context = torch.randn(1, 8, 8, 12), torch.randn(1, 8, 4, 6)
    expected = module(x, context)
    with capture_path(module) as observed:
        output = module(x, context)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    with intervention(module, "shuffled_condition", observed["condition"]):
        torch.testing.assert_close(module(x, context), expected, atol=0, rtol=0)
    with intervention(module, "shuffled_condition", observed["condition"].flip(-1)):
        assert (module(x, context) - expected).abs().max() > 0
    values = observed["contribution"]
    assert values["actual_residual_relative_l2"] > 0
    assert values["projected_residual_relative_l2"] > 0
    channel = Attention.forward(module, x)
    rms = float((output - channel).square().mean().sqrt())
    assert values["projected_residual_rms"] == pytest.approx(rms, rel=1e-6)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in module.modules())


@torch.inference_mode()
def test_no_condition_changes_only_conditional_logit_and_all_overrides_restore():
    module = layer()
    x, context = torch.randn(1, 8, 8, 12), torch.randn(1, 8, 4, 6)
    original_state = copy.deepcopy(module.state_dict())
    native = module(x, context)
    with intervention(module, "no_condition"):
        actual = module(x, context)
        other_context = module(x, context.flip(-1))
    torch.testing.assert_close(actual, other_context, atol=0, rtol=0)
    assert (actual - native).abs().max() > 0
    for mode in ("gamma_zero", "no_condition", "shuffled_condition"):
        with pytest.raises(RuntimeError, match="intentional"):
            with intervention(module, mode, torch.randn(1, 8, 4, 6)):
                raise RuntimeError("intentional")
    with pytest.raises(RuntimeError, match="intentional"):
        with capture_path(module):
            raise RuntimeError("intentional")
    torch.testing.assert_close(module(x, context), native, atol=0, rtol=0)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in module.modules())
    assert all(name not in module.__dict__ for name in ("forward", "spatial", "_attend"))
    for name, value in module.state_dict().items():
        torch.testing.assert_close(value, original_state[name], atol=0, rtol=0)


def test_gradients_are_raw_l1_no_update_and_gamma_separate():
    torch.manual_seed(72)
    model = AdaIR(dim=8, num_blocks=[3, 1, 1, 1], num_refinement_blocks=1,
                  heads=[1, 1, 2, 4], configuration="context_spatial_context").eval().requires_grad_(False)
    attention = model.get_submodule(TARGET)
    attention.requires_grad_(True)
    with torch.no_grad():
        attention.gamma.fill_(.2)
    state = copy.deepcopy(model.state_dict())
    image, target = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    expected = torch.nn.functional.l1_loss(model(image), target).item()
    loss, vectors = task_gradients(model, attention, image, target)
    assert loss == expected
    assert vectors["gamma"].numel() == 1
    assert vectors["new_matching"].norm() > 0
    assert "gamma" not in [name for name, _ in gradient_groups(attention)["new_matching"]]
    assert all(p.grad is None for p in model.parameters())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)


def test_zero_gradients_have_null_cosine_not_false_conflict():
    assert cosine(torch.zeros(3), torch.ones(3)) is None
    assert cosine(torch.ones(3), -torch.ones(3)) == pytest.approx(-1.)
    assert cosine(torch.tensor([1., 0.]), torch.tensor([0., 1.])) == 0
    assert cosine(torch.tensor([1e-30]), torch.tensor([-1e-30])) == pytest.approx(-1.)


def test_hash_selection_and_donors_are_deterministic_task_matched():
    samples = [dict(de_type=t, clean_id=str(i)) for t in range(3) for i in range(10)]
    indices = select_indices(samples, [0, 1, 2], 3, 71)
    assert len(indices) == 9
    assert len({tuple(samples[i]["clean_id"] for i in indices if samples[i]["de_type"] == task)
                for task in range(3)}) == 1
    records = [dict(index=i, task=samples[i]["de_type"]) for i in indices]
    donors = shuffle_donors(records)
    assert all(i != donor and samples[i]["de_type"] == samples[donor]["de_type"]
               for i, donor in donors.items())
    assert shuffle_donors([dict(index=2, task="rain")]) == {2: None}


def test_cluster_ci_does_not_invent_independent_scenes():
    result = bootstrap_mean([1., 2., 3.], ["same"] * 3, 100, 72)
    assert result == dict(mean=2., ci95_low=None, ci95_high=None, clusters=1)
    result = bootstrap_mean([1., 2., 3.], ["a", "b", "c"], 100, 72)
    assert result["ci95_low"] <= 2 <= result["ci95_high"]


def test_dry_run_never_reads_checkpoint_or_writes(tmp_path):
    output = tmp_path / "audit"
    args = parser().parse_args(["--ckpt", "missing.ckpt", "--output", str(output), "--dry-run"])
    run(args)
    assert not output.exists()
    output.mkdir()
    with pytest.raises(FileExistsError):
        run(args)


def configure_tiny_audit(monkeypatch, tmp_path):
    import experiments.spatial_path_audit as audit

    def tiny(**kwargs):
        return AdaIR(dim=8, num_blocks=[3, 1, 1, 1], num_refinement_blocks=1,
                     heads=[1, 1, 2, 4], **kwargs)

    model = tiny(configuration="context_spatial_context")
    with torch.no_grad():
        model.get_submodule(TARGET).gamma.fill_(.2)
    ckpt = tmp_path / "tiny.ckpt"
    torch.save(dict(state_dict={"net." + key: value for key, value in model.state_dict().items()},
                    epoch=0, global_step=1,
                    hyper_parameters=dict(source_sha256="source", training_data_sha256="data")), ckpt)

    class Dataset:
        def __init__(self, split):
            self.sample_ids = [dict(de_type=0, clean_id=f"{split}_{index}.png") for index in range(2)]
            self.images = [torch.rand(3, 32, 32) for _ in range(2)]
            self.targets = [torch.rand(3, 32, 32) for _ in range(2)]

        def __getitem__(self, key):
            index = key[0] if isinstance(key, tuple) else key
            return (self.sample_ids[index]["clean_id"], 0), self.images[index], self.targets[index]

    data_args = SimpleNamespace(**{key: "unused" for key in
        ("data_file_dir", "denoise_dir", "derain_dir", "dehaze_dir", "gopro_dir", "enhance_dir")})
    validation, training = Dataset("validation"), Dataset("train")
    monkeypatch.setattr(audit, "AdaIR", tiny)
    monkeypatch.setattr(audit, "source_digest", lambda: "source")
    monkeypatch.setattr(audit, "training_data_digest", lambda: "data")
    monkeypatch.setattr(audit, "build_datasets", lambda args: (validation, training, data_args))
    args = parser().parse_args(["--ckpt", str(ckpt), "--output", str(tmp_path / "audit"),
        "--device", "cpu", "--tasks", "denoise_15", "--max-per-task", "2",
        "--gradient-rounds", "1", "--gradient-batch-size", "1", "--bootstrap", "10"])
    return audit, args


def test_complete_audit_saves_gradient_progress_after_native_cache_release(monkeypatch, tmp_path):
    audit, args = configure_tiny_audit(monkeypatch, tmp_path)
    audit.run(args)
    progress = json.loads((args.output / "progress.json").read_text())
    assert progress["status"] == "complete"
    assert progress["native_completed"] == 2
    assert progress["gradient_rows"] > 0
    assert (args.output / "immutability.json").is_file()
    assert json.loads((args.output / "summary.json").read_text())["gradient_norms"]


def test_gradient_failure_marks_new_output_failed_without_overwriting_existing(monkeypatch, tmp_path):
    audit, args = configure_tiny_audit(monkeypatch, tmp_path)

    def fail(*args):
        raise RuntimeError("intentional gradient failure")

    monkeypatch.setattr(audit, "task_gradients", fail)
    with pytest.raises(RuntimeError, match="intentional gradient failure"):
        audit.run(args)
    progress_path = args.output / "progress.json"
    progress = json.loads(progress_path.read_text())
    assert progress["status"] == "failed"
    assert progress["phase"] == "interventions"
    assert progress["error_type"] == "RuntimeError"
    before = progress_path.read_bytes()
    with pytest.raises(FileExistsError):
        audit.run(args)
    assert progress_path.read_bytes() == before
