import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import yaml

import evaluate_experiment as evaluator
from scripts import run_frequency_validation_suite as suite
from utils.evaluation_progress import atomic_json, evaluation_protocol, load_progress


def completed_run(root, tag, scope, arm, complete=True):
    name = f"cart-{tag}-{scope}-{arm}-15-seed{suite.SEED}"
    logs = root / "experiment_logs" / name / "version_0"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "hparams.yaml").write_text(yaml.safe_dump(suite.expected_hparams(scope, arm)))
    directory = root / "experiment_checkpoints" / name
    directory.mkdir(parents=True, exist_ok=True)
    if complete:
        atomic_json(directory / "training_complete.json", dict(status="complete", requested_epochs=15,
                                                               completed_epochs=15, global_step=5760))
        (directory / "best-macro-008-0.001.ckpt").write_bytes(b"synthetic checkpoint metadata only")
    else:
        (directory / "last.ckpt").write_bytes(b"synthetic interrupted checkpoint metadata only")
    return dict(arm=arm, scope=scope, tag=tag, run_name=name)


def make_test_data(root):
    folders = {"enhance/lol/input", "enhance/lol/target", "denoise/bsd68",
               "derain/Rain100L/input", "derain/Rain100L/target",
               "dehaze/input", "dehaze/target", "deblur/gopro/input", "deblur/gopro/target"}
    for index, folder in enumerate(sorted(folders)):
        path = root / folder / "001.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        values = (np.arange(32*32*3).reshape(32, 32, 3) % 170 + index * 3).astype(np.uint8)
        Image.fromarray(values).save(path)


def test_completed_resume_partial_and_mismatched_configuration_are_distinguished(tmp_path):
    job = completed_run(tmp_path, "study", "decoder", "original")
    assert suite.training_status(tmp_path, job) == "complete"
    job = completed_run(tmp_path, "study", "decoder", "frequency", complete=False)
    assert suite.training_status(tmp_path, job) == "resume"
    logs = tmp_path / "experiment_logs/cart-study-decoder-experts-15-seed20261013"
    logs.mkdir(parents=True)
    sentinel = logs / "partial.log"
    sentinel.write_text("keep this interrupted first epoch")
    selected = suite.select_job(tmp_path, "study", "decoder", "experts")
    assert selected["tag"] == "study-retry1" and sentinel.read_text().startswith("keep")
    assert suite.training_status(tmp_path, selected) == "new"
    path = tmp_path / "experiment_logs" / job["run_name"] / "version_0/hparams.yaml"
    actual = suite.expected_hparams("decoder", "frequency")
    actual["learning_rate"] = .01
    path.write_text(yaml.safe_dump(actual))
    with pytest.raises(RuntimeError, match="learning_rate"):
        suite.training_status(tmp_path, job)


def test_only_complete_noise_family_and_five_family_macros_are_emitted():
    raw = {dataset[0]: ((20 if "denoise" in dataset[0] else 30), .9) for dataset in suite.DATASETS}
    assert suite.expanded_metrics(raw)["five_family_macro"][0] == pytest.approx(28)
    del raw["denoise_bsd68_sigma50"]
    result = suite.expanded_metrics(raw)
    assert "denoise_family" not in result and "five_family_macro" not in result


def test_dry_run_has_no_training_or_result_writes(tmp_path, monkeypatch, capsys):
    args = suite.build_parser().parse_args(["--tag", "study", "--dry-run", "--output-root", str(tmp_path / "outputs")])
    monkeypatch.setattr(suite, "suite_identity", lambda *a: {"test": "same"})
    monkeypatch.setattr(suite, "command_for_training", lambda *a: ["never-execute-training"])
    suite.run(args, tmp_path)
    assert not (tmp_path / "outputs").exists()
    assert len(list(tmp_path.iterdir())) == 0
    assert "official + 8 models" in capsys.readouterr().out


def test_real_cpu_identity_evaluation_resumes_per_image_and_rejects_changed_protocol(tmp_path, monkeypatch):
    data = tmp_path / "data"
    make_test_data(data)
    arguments = ["evaluate_experiment.py", "--identity-baseline", "--cpu", "--tasks", "derain",
                 "--data-root", str(data), "--output-root", str(tmp_path / "results"),
                 "--save-images", "--resume-evaluation"]
    monkeypatch.setattr("sys.argv", arguments)
    evaluator.main()
    output = tmp_path / "results/input_baseline/standard_test_inputs"
    assert (output / "evaluation_complete.json").is_file()
    metrics = (output / "per_image_metrics.csv").read_text()
    def forbidden(*args, **kwargs):
        raise AssertionError("A completed saved image must not be recomputed")
    monkeypatch.setattr(evaluator, "metrics", forbidden)
    evaluator.main()
    assert (output / "per_image_metrics.csv").read_text() == metrics
    monkeypatch.setattr("sys.argv", [*arguments, "--seed", "10"])
    with pytest.raises(RuntimeError, match="protocol/checkpoint/data/code changed"):
        evaluator.main()


def test_incomplete_image_progress_survives_an_interruption(tmp_path, monkeypatch):
    data = tmp_path / "data"
    make_test_data(data)
    for folder in ("derain/Rain100L/input", "derain/Rain100L/target"):
        Image.open(data / folder / "001.png").save(data / folder / "002.png")
    argv = ["evaluate_experiment.py", "--identity-baseline", "--cpu", "--tasks", "derain",
            "--data-root", str(data), "--output-root", str(tmp_path / "results"),
            "--save-images", "--resume-evaluation"]
    monkeypatch.setattr("sys.argv", argv)
    original = evaluator.metrics
    calls = []
    def interrupt(prediction, target):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("synthetic interruption")
        return original(prediction, target)
    monkeypatch.setattr(evaluator, "metrics", interrupt)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        evaluator.main()
    output = tmp_path / "results/input_baseline/standard_test_inputs"
    with (output / "per_image_metrics.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 1
    calls.clear()
    monkeypatch.setattr(evaluator, "metrics", lambda a, b: (calls.append(1) or original(a, b)))
    evaluator.main()
    assert len(calls) == 1
    with (output / "per_image_metrics.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_full_queue_skips_completed_training_preserves_partial_and_reruns_nothing(tmp_path, monkeypatch):
    make_test_data(tmp_path / "data")
    official = tmp_path / "ckpt/adair5d.ckpt"
    official.parent.mkdir()
    official.write_bytes(b"synthetic official checkpoint, never loaded as torch")
    completed_run(tmp_path, "study", "decoder", "original")
    completed_run(tmp_path, "study", "decoder", "frequency")
    partial = tmp_path / "experiment_logs/cart-study-decoder-experts-15-seed20261013"
    partial.mkdir(parents=True)
    (partial / "partial.log").write_text("preserved")
    monkeypatch.setattr(suite, "suite_identity", lambda *a: {"test": "same"})
    monkeypatch.setattr(suite, "command_for_training", lambda root, tag, scope, arm, resume=False:
                        ["FAKE_TRAIN", tag, scope, arm, str(resume)])
    train_calls, eval_calls = [], []
    def execute(command, **kwargs):
        if command[0] == "FAKE_TRAIN":
            train_calls.append(command)
            completed_run(tmp_path, command[1], command[2], command[3])
        else:
            parsed = evaluator.build_parser().parse_args(command[2:])
            eval_calls.append(parsed)
            variant = parsed.model_variant
            dataset = next(d for d in suite.DATASETS if d[1] == parsed.tasks[0]
                           and (d[3] is None or d[3] == parsed.denoise_sigmas[0]))
            output = suite.piece_directory(parsed, variant)
            protocol = evaluation_protocol(parsed, variant)
            load_progress(output, protocol)
            rows = []
            for path in evaluator.image_paths(parsed.data_root / dataset[2]):
                png = output / "restored_images" / dataset[0] / path.name
                png.parent.mkdir(parents=True, exist_ok=True)
                Image.open(path).save(png)
                rows.append(dict(dataset=dataset[0], input=str(path), target=str(path),
                                 restored=str(png), psnr=30.0, ssim=.9))
            evaluator.write_csv(output / "per_image_metrics.csv", rows,
                                ["dataset", "input", "target", "restored", "psnr", "ssim"])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(suite.subprocess, "run", execute)
    args = suite.build_parser().parse_args(["--tag", "study", "--data-root", str(tmp_path / "data"),
                                          "--output-root", str(tmp_path / "outputs")])
    suite.run(args, tmp_path)
    assert len(train_calls) == 6 and len(eval_calls) == 9 * 7
    assert (partial / "partial.log").read_text() == "preserved"
    output = tmp_path / "outputs/study"
    assert (output / "suite_complete.json").is_file()
    with (output / "comparisons.csv").open() as handle:
        comparisons = list(csv.DictReader(handle))
    assert any(r["comparison"] == "scope_interaction__frequency_minus_original"
               and r["dataset"] == "five_family_macro" for r in comparisons)
    manifest = json.loads((output / "suite_manifest.json").read_text())
    manifest["checkpoint_policy_migrations"] = [{"reason": "preserve audited save-policy change"}]
    atomic_json(output / "suite_manifest.json", manifest)
    suite.run(args, tmp_path)
    assert len(train_calls) == 6 and len(eval_calls) == 9 * 7
    assert json.loads((output / "suite_manifest.json").read_text())["checkpoint_policy_migrations"] == manifest["checkpoint_policy_migrations"]
