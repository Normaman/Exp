import json
from pathlib import Path

import pytest
import torch

from experiments.aflb_wavelet import run
from experiments.aflb_wavelet.model import AdaIR as Wavelet
from experiments.official_msfn.model import AdaIR as Legacy


def test_native_legacy_control_is_same_model_except_provenance_markers():
    options = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=2, heads=[1, 1, 2, 4])
    torch.manual_seed(42)
    old = Legacy(**options, configuration="official_msfn_control").eval()
    torch.manual_seed(42)
    new = Wavelet(**options, configuration="wavelet_fre3_control").eval()
    left, right = dict(old.named_parameters()), dict(new.named_parameters())
    assert left.keys() == right.keys()
    for key in left:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
        assert old.is_adapter_parameter(key) == new.is_adapter_parameter(key)
    x = torch.rand(1, 3, 32, 40)
    with torch.no_grad():
        torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)


def test_reuse_checks_protocol_completion_and_evidence(monkeypatch, tmp_path):
    source = tmp_path / "old_suite"
    source.mkdir()
    config = {"arms": ["control", "single", "multi"], "source_sha256": "unchanged"}
    job = dict(arm="control", run_name="legacy-control")
    (source / "suite_manifest.json").write_text(json.dumps(dict(configuration=config, jobs=[job])))
    checkpoints = tmp_path / "experiment_checkpoints/legacy-control"
    checkpoints.mkdir(parents=True)
    for name in ["last.ckpt", "best-macro-008.ckpt", "training_complete.json"]:
        (checkpoints / name).write_text("evidence")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run.existing, "configuration", lambda *a: config)
    monkeypatch.setattr(run.existing, "training_status", lambda *a: "complete")
    monkeypatch.setattr(run.existing, "best_checkpoint", lambda *a: checkpoints / "best-macro-008.ckpt")
    args = run.parser().parse_args(["--reuse-control-from", str(source)])
    imported = run.reused_control(args, None, dict(run_name="stopped-control"))
    assert run.variant(args, imported) == "cart_ablation_official_msfn_control"
    assert run.training_status(args, imported) == "complete"
    with pytest.raises(RuntimeError, match="never be retrained"):
        run.train_command(args, imported)
    monkeypatch.setattr(run.existing, "configuration", lambda *a: {**config, "source_sha256": "changed"})
    with pytest.raises(RuntimeError, match="protocol changed"):
        run.reused_control(args, None, None)
    (checkpoints / "last.ckpt").write_text("tampered")
    with pytest.raises(RuntimeError, match="evidence changed"):
        run.training_status(args, imported)


def test_prepare_migrates_once_without_starting_training(monkeypatch, tmp_path):
    source = tmp_path / "official.ckpt"
    source.touch()
    args = run.parser().parse_args(["--init-official", str(source), "--output-root", str(tmp_path / "out"),
        "--tasks", "derain", "--reuse-control-from", str(tmp_path / "old_suite"), "--prepare-only"])
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "configuration", lambda *a: {"source_sha256": "new"})
    monkeypatch.setattr(run, "reused_control", lambda *a: dict(
        arm="control", run_name="old-complete", reused_control={"file_sha256": {}, "interrupted_duplicate": "stopped"}))
    monkeypatch.setattr(run, "training_status", lambda a, j: "complete" if j.get("reused_control") else "new")
    monkeypatch.setattr(run, "validation_best", lambda *a: None)
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **kw: pytest.fail("Must not start training"))
    monkeypatch.setattr(run.existing, "ensure_gpu_idle", lambda: pytest.fail("No GPU work in prepare-only"))
    output = args.output_root / args.tag
    output.mkdir(parents=True)
    old = dict(configuration={"source_sha256": "old"}, jobs=[dict(arm=arm, run_name=arm) for arm in run.ARMS])
    (output / "suite_manifest.json").write_text(json.dumps(old))
    run.run(args)
    actual = json.loads((output / "suite_manifest.json").read_text())
    assert actual["jobs"][0]["run_name"] == "old-complete"
    assert json.loads((output / "suite_manifest.before_control_reuse.json").read_text()) == old
    # Ordinary launcher needs no reuse flag after preparing the persistent job.
    args.reuse_control_from = None
    run.run(args)
    assert json.loads((output / "suite_manifest.json").read_text()) == actual


def test_refuse_source_migration_after_new_arm_started(monkeypatch, tmp_path):
    source = tmp_path / "official.ckpt"
    source.touch()
    args = run.parser().parse_args(["--init-official", str(source), "--output-root", str(tmp_path / "out"),
        "--tasks", "derain", "--reuse-control-from", str(tmp_path / "old_suite"), "--prepare-only"])
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "configuration", lambda *a: {"source_sha256": "new"})
    monkeypatch.setattr(run, "reused_control", lambda *a: dict(arm="control", run_name="old", reused_control={}))
    output = args.output_root / args.tag
    output.mkdir(parents=True)
    saved = dict(configuration={"source_sha256": "old"}, jobs=[dict(arm=arm, run_name=arm) for arm in run.ARMS])
    (output / "suite_manifest.json").write_text(json.dumps(saved))
    (tmp_path / "experiment_logs/identity").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="non-control training started"):
        run.run(args)
    assert json.loads((output / "suite_manifest.json").read_text()) == saved
