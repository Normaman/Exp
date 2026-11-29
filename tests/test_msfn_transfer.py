from contextlib import nullcontext

import pytest
import torch

from experiments.msfn_initialization_audit import capture_forward
from experiments.official_msfn.model import AdaIR
from net.model_original import AdaIR as Original
from experiments.msfn_transfer import (freeze_for_fitting, local_loss, ffn_state, restore_ffns,
                                       per_image_nmse, family_mean, validate, parser)

KWARGS = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=2, heads=[1, 1, 2, 4], task_dim=8)


def models(arm="multi"):
    torch.set_num_threads(2)
    source = Original(**{k: v for k, v in KWARGS.items() if k != "task_dim"}).state_dict()
    teacher = AdaIR(**KWARGS, configuration="official_msfn_control")
    student = AdaIR(**KWARGS, configuration=f"official_msfn_{arm}")
    teacher.load_state_dict(source, strict=False)
    student.load_state_dict(source, strict=False)
    return teacher, student


@pytest.mark.parametrize("arm", ["single", "multi"])
def test_fit_updates_only_replacement_ffns_and_does_not_modify_teacher(arm):
    teacher, student = models(arm)
    parameters = freeze_for_fitting(student, teacher)
    assert {id(p) for p in parameters} == {id(p) for n, p in student.named_parameters()
                                         if student.is_adapter_parameter(n)}
    before = {n: p.clone() for n, p in student.named_parameters()}
    source = {n: p.clone() for n, p in teacher.named_parameters()}
    image = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        _, features = capture_forward(teacher, image)
    optimizer = torch.optim.AdamW(parameters, lr=5e-5, weight_decay=0.)
    loss = local_loss(student, features)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
    assert all(p.grad is None for p in teacher.parameters())
    optimizer.step()
    assert any(not torch.equal(p, before[n]) for n, p in student.named_parameters() if student.is_adapter_parameter(n))
    assert all(torch.equal(p, before[n]) for n, p in student.named_parameters() if not student.is_adapter_parameter(n))
    assert all(torch.equal(p, source[n]) for n, p in teacher.named_parameters())


def test_restore_only_ffns_rejects_partial_or_extra_state():
    _, student = models()
    saved = ffn_state(student)
    restore_ffns(student, saved)
    assert saved
    with pytest.raises(ValueError):
        restore_ffns(student, {})
    with pytest.raises(ValueError):
        restore_ffns(student, {**saved, "output.weight": student.output.weight})


def test_normalized_loss_and_family_balance_are_not_task_count_weighted():
    target = torch.ones(2, 3, 4, 4)
    torch.testing.assert_close(per_image_nmse(target * 2, target), torch.ones(2))
    assert torch.isfinite(per_image_nmse(target, target * 0)).all()
    rows = [dict(task=f"denoise_{s}", score=2.) for s in (15, 25, 50)]
    rows += [dict(task="derain", score=4.)]
    assert family_mean(rows, "score") == 3.


def test_validate_reports_native_psnr_and_function_error_without_gradients():
    teacher, student = models()
    freeze_for_fitting(student, teacher)
    image = torch.rand(3, 32, 32)
    dataset = [((["sample"], 3), image, image)]
    rows = validate(student, teacher, dataset, [0], torch.device("cpu"), nullcontext, 0)
    assert len(rows) == 1 and rows[0]["task"] == "derain"
    assert rows[0]["ffn_nmse"] >= 0 and rows[0]["native_teacher_mse"] >= 0
    assert all(p.grad is None for p in student.parameters())
    defaults = parser().parse_args([])
    assert defaults.arms == ["single", "multi"]
    assert defaults.fit_epochs == 3


def test_end_to_end_fit_resume_and_export_match_uninterrupted_run(monkeypatch, tmp_path):
    import experiments.msfn_transfer as fit
    from experiments.official_msfn.data import EpochWeightedSampler

    torch.manual_seed(99)
    official = tmp_path / "official.ckpt"
    torch.save(Original(**{k: v for k, v in KWARGS.items() if k != "task_dim"}).state_dict(), official)
    generator = torch.Generator().manual_seed(11)
    image = torch.rand(3, 32, 32, generator=generator)

    class ToyTraining:
        sampler = EpochWeightedSampler([1., 1.], 2, 20261013)

        def __getitem__(self, key):
            return (["sample"], 3), image, image

        def __len__(self):
            return 2

    monkeypatch.setattr(fit, "AdaIR", lambda **kw: AdaIR(**KWARGS, **kw))
    args = parser().parse_args(["--device", "cpu", "--precision", "32", "--workers", "0",
        "--fit-epochs", "2", "--samples-per-epoch", "2", "--batch-size", "1", "--accumulate", "2",
        "--official", str(official), "--output-root", str(tmp_path), "--tag", "full"])
    recipe = dict(seed=20261013, fit_epochs=2)
    validation = [((["sample"], 3), image, image)]
    fit.fit_arm(args, "multi", ToyTraining(), validation, [0], recipe)
    full = torch.load(tmp_path / "full/multi/fit_last.pt", weights_only=False)
    args.tag = "resumed"
    original_save = fit.atomic_torch

    def interrupted_save(path, payload):
        original_save(path, payload)
        if path.name == "fit_last.pt" and payload["epochs_completed"] == 1:
            raise InterruptedError("Simulated interruption after a complete fitting epoch")

    monkeypatch.setattr(fit, "atomic_torch", interrupted_save)
    with pytest.raises(InterruptedError):
        fit.fit_arm(args, "multi", ToyTraining(), validation, [0], recipe)
    monkeypatch.setattr(fit, "atomic_torch", original_save)
    fit.fit_arm(args, "multi", ToyTraining(), validation, [0], recipe)
    resumed = torch.load(tmp_path / "resumed/multi/fit_last.pt", weights_only=False)
    assert resumed["epochs_completed"] == full["epochs_completed"] == 2
    for name, value in full["ffn_state"].items():
        torch.testing.assert_close(value, resumed["ffn_state"][name], rtol=0, atol=0)
    native = torch.load(tmp_path / "resumed/multi/best_init.ckpt", weights_only=False)
    fresh = AdaIR(**KWARGS, configuration="official_msfn_multi")
    fresh.load_state_dict({n.removeprefix("net."): v for n, v in native["state_dict"].items()}, strict=True)
    assert native["transfer"]["fit_epoch"] == resumed["best_epoch"]
    saved_teacher = torch.load(official, weights_only=False)
    for name, value in saved_teacher.items():
        if not name.startswith(fresh.replacement_prefixes):
            torch.testing.assert_close(value, fresh.state_dict()[name], rtol=0, atol=0)
    # Completed runs are verified and skipped without touching their artifacts.
    path = tmp_path / "resumed/multi/best_init.ckpt"
    timestamp = path.stat().st_mtime_ns
    fit.fit_arm(args, "multi", ToyTraining(), validation, [0], recipe)
    assert path.stat().st_mtime_ns == timestamp
    with pytest.raises(RuntimeError, match="changed"):
        fit.fit_arm(args, "multi", ToyTraining(), validation, [0], {**recipe, "fit_epochs": 3})
