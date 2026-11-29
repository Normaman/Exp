import pytest

from experiments.msfn_transfer_single import stopping_reason, parser, task_metrics


def rows(sequence, rain_sequence=None):
    result = []
    for epoch, value in enumerate(sequence):
        for task in ("denoise_15", "denoise_25", "denoise_50", "derain", "dehaze", "enhance", "deblur"):
            native = rain_sequence[epoch] if task == "derain" and rain_sequence is not None else value
            result.append(dict(epoch=epoch, task=task, ffn_nmse=value, native_teacher_mse=native))
    return result


def test_no_plateau_stop_before_minimum():
    assert stopping_reason(rows([1.] * 6), 12) is None


def test_both_errors_must_plateau_for_three_checks():
    assert stopping_reason(rows([1.] * 7), 12) == "validation_plateau"
    assert stopping_reason(rows([1., .8, .6, .5, .4, .3, .2]), 12) is None
    # Any family still making progress prevents a misleading macro plateau.
    assert stopping_reason(rows([1.] * 7, [1., .9, .8, .7, .6, .5, .4]), 12) is None


def test_native_regression_and_budget_are_not_called_convergence():
    assert stopping_reason(rows([1., .8, .6, .5, .6, .6, .6]), 12) == "native_output_regression"
    assert stopping_reason(rows([1., .8, .6, .5, .4, .3, .2]), 6) == "budget_limit"


def test_single_continuation_defaults_and_family_weighting():
    args = parser().parse_args([])
    assert args.max_epochs == 12 and args.min_epochs == 6 and args.patience == 3
    assert args.min_relative_improvement == .01
    assert "single" in str(args.source)
    values = task_metrics(rows([2.]))
    assert values["denoise", "ffn_nmse"] == pytest.approx(2.)


def test_inherited_optimizer_continuation_and_resume_are_exact(monkeypatch, tmp_path):
    import json
    import torch
    from experiments import msfn_transfer as base
    from experiments import msfn_transfer_single as single
    from experiments.official_msfn.data import EpochWeightedSampler
    from experiments.official_msfn.model import AdaIR
    from net.model_original import AdaIR as Original
    from utils.evaluation_progress import file_digest

    kwargs = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=2, heads=[1, 1, 2, 4])
    torch.set_num_threads(2)
    torch.manual_seed(83)
    official = tmp_path / "official.ckpt"
    torch.save(Original(**kwargs).state_dict(), official)
    image = torch.rand(3, 32, 32)

    class Data:
        sampler = EpochWeightedSampler([1., 1.], 2, 20261013)

        def __len__(self):
            return 2

        def __getitem__(self, key):
            return (["sample"], 3), image, image

    monkeypatch.setattr(base, "AdaIR", lambda **kw: AdaIR(**kwargs, task_dim=8, **kw))
    fit_args = base.parser().parse_args(["--device", "cpu", "--precision", "32", "--workers", "0",
        "--fit-epochs", "2", "--samples-per-epoch", "2", "--batch-size", "1", "--accumulate", "2",
        "--official", str(official), "--output-root", str(tmp_path), "--tag", "source"])
    recipe = {k: v for k, v in vars(fit_args).items()
              if k not in {"tag", "output_root", "dry_run", "arms", "official"}}
    recipe.update(seed=20261013, official=str(official))
    validation = [((["sample"], 3), image, image)]
    base.fit_arm(fit_args, "single", Data(), validation, [0], recipe)
    source = tmp_path / "source/single"
    original_hash = file_digest(source / "fit_last.pt")
    args = single.parser().parse_args(["--source", str(source), "--output-root", str(tmp_path),
        "--tag", "continued", "--max-epochs", "4", "--min-epochs", "4"])
    _, inherited, continued_args, lineage = single.load_source(args)
    continued_recipe = json.loads(json.dumps(dict(recipe, arm="single", lineage=lineage,
                                                 fit_epochs=4, continuation_source_sha256="test")))
    save = base.atomic_torch

    def interrupt(path, state):
        save(path, state)
        if path.name == "fit_last.pt" and state["epochs_completed"] == 3:
            raise InterruptedError("After first continuation epoch")

    monkeypatch.setattr(base, "atomic_torch", interrupt)
    with pytest.raises(InterruptedError):
        single.continue_fit(args, continued_args, Data(), validation, [0], continued_recipe, inherited)
    monkeypatch.setattr(base, "atomic_torch", save)
    single.continue_fit(args, continued_args, Data(), validation, [0], continued_recipe, inherited)
    continued = torch.load(tmp_path / "continued/single/fit_last.pt", weights_only=False)
    assert continued["epochs_completed"] == 4
    assert file_digest(source / "fit_last.pt") == original_hash
    # Compare to the unchanged fitting algorithm run uninterrupted for four epochs.
    fit_args.tag, fit_args.fit_epochs = "uninterrupted", 4
    base.fit_arm(fit_args, "single", Data(), validation, [0], {**recipe, "fit_epochs": 4})
    full = torch.load(tmp_path / "uninterrupted/single/fit_last.pt", weights_only=False)
    for name, value in full["ffn_state"].items():
        torch.testing.assert_close(value, continued["ffn_state"][name], rtol=0, atol=0)
    completion = json.loads((tmp_path / "continued/single/complete.json").read_text())
    assert completion["fit_epochs"] == 4 and completion["additional_epochs"] == 2
    assert not completion["reconstruction_training_started"]
