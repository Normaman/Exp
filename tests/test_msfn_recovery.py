import json
from pathlib import Path

import pytest

from experiments import msfn_recovery as recovery


@pytest.mark.parametrize("arm", ["fitted", "control", "random"])
def test_sources_are_distinct_but_restoration_budgets_match(arm):
    args = recovery.parser().parse_args([])
    job = dict(arm=arm, run_name="test")
    command = recovery.train_command(args, job)
    value = lambda key: command[command.index(key)+1]
    assert value("--model-variant") == recovery.VARIANTS[arm]
    assert value("--reference-backbone") == "ckpt/adair5d.ckpt"
    assert Path(value("--init-backbone")) == recovery.initialization(args, arm)
    assert value("--epochs") == "30"
    assert value("--samples-per-epoch") == "3072"
    assert value("--patch-size") == "192"
    assert value("--cart-backbone-scope") == "decoder_latent"
    assert value("--cart-train-scope") == "frequency"
    assert float(value("--cart-backbone-lr")) == 2e-6
    assert float(value("--lr")) == 5e-6
    assert float(value("--new-module-lr")) == 5e-5
    assert value("--warmup-updates") == "384"
    assert "--resume" not in command
    resumed = recovery.train_command(args, job, resume=True)
    assert "--init-backbone" not in resumed
    assert Path(resumed[resumed.index("--resume")+1]).name == "last.ckpt"


def test_default_runs_only_fitted_single():
    args = recovery.parser().parse_args([])
    assert args.arms == ["fitted"]
    assert args.phase == "train" and args.epochs == 30


def test_dry_run_does_not_train_or_write(monkeypatch, tmp_path, capsys):
    args = recovery.parser().parse_args(["--dry-run", "--output-root", str(tmp_path / "out")])
    monkeypatch.setattr(recovery, "fitted_provenance", lambda args: {"fit_epoch": 12})
    monkeypatch.setattr(recovery, "file_digest", lambda path: "test")
    monkeypatch.setattr(recovery, "training_status", lambda *a: "new")
    def forbidden(*a, **kw):
        raise AssertionError("Dry run must not start training or require an idle GPU")
    monkeypatch.setattr(recovery.subprocess, "run", forbidden)
    monkeypatch.setattr(recovery.study, "ensure_gpu_idle", forbidden)
    recovery.run(args)
    assert not args.output_root.exists()
    text = capsys.readouterr().out
    assert "11520" in text and "initialization ONLY" in text


def test_queue_runs_requested_arms_serially_and_reports(monkeypatch, tmp_path):
    args = recovery.parser().parse_args(["--arms", "fitted", "control", "random",
                                        "--output-root", str(tmp_path / "out")])
    monkeypatch.setattr(recovery, "fitted_provenance", lambda args: {"fit_epoch": 12})
    monkeypatch.setattr(recovery, "file_digest", lambda path: "test")
    states = dict(fitted="new", control="complete", random="resume")
    monkeypatch.setattr(recovery, "training_status", lambda a, j: states[j["arm"]])
    monkeypatch.setattr(recovery.study, "ensure_gpu_idle", lambda: None)
    monkeypatch.setattr(recovery, "reports", lambda *a: None)
    calls = []
    def execute(command, **kw):
        calls.append(command)
        name = command[command.index("--run-name")+1]
        arm = "fitted" if "-fitted-" in name else "random"
        states[arm] = "complete"
    monkeypatch.setattr(recovery.subprocess, "run", execute)
    recovery.run(args)
    assert len(calls) == 2
    assert "--init-backbone" in calls[0] and "--resume" in calls[1]
    manifest = args.output_root / args.tag / "recovery_manifest.json"
    assert [j["arm"] for j in json.loads(manifest.read_text())["jobs"]] == ["fitted", "control", "random"]


def test_resume_metadata_keeps_fitted_init_separate_from_official_reference(monkeypatch, tmp_path):
    import yaml
    monkeypatch.setattr(recovery, "ROOT", tmp_path)
    args = recovery.parser().parse_args(["--init-fitted", str(tmp_path / "fitted.ckpt"),
                                        "--init-official", str(tmp_path / "official.ckpt")])
    job = dict(arm="fitted", run_name="recovery")
    directory = tmp_path / "experiment_checkpoints/recovery"
    directory.mkdir(parents=True)
    (directory / "last.ckpt").touch()
    logs = tmp_path / "experiment_logs/recovery/version_0"
    logs.mkdir(parents=True)
    metadata = dict(model_variant=recovery.VARIANTS["fitted"], max_epochs=30,
        learning_rate=args.lr, cart_backbone_learning_rate=args.backbone_lr,
        new_module_learning_rate=args.replacement_lr, cart_backbone_scope="decoder_latent",
        cart_train_scope="frequency", loss="final_L1_only", sampling_strategy=args.sampling_strategy,
        updates_per_epoch=384, warmup_updates=args.warmup_updates,
        lr_start_factor=args.lr_start_factor, lr_min_factor=args.lr_min_factor,
        init_backbone=str(args.init_fitted), reference_backbone=str(args.init_official))
    path = logs / "hparams.yaml"
    path.write_text(yaml.safe_dump(metadata))
    assert recovery.training_status(args, job) == "resume"
    metadata["reference_backbone"] = str(args.init_fitted)
    path.write_text(yaml.safe_dump(metadata))
    with pytest.raises(RuntimeError, match="weight source"):
        recovery.training_status(args, job)
