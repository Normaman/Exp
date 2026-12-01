import json
from pathlib import Path

import pytest

from experiments.local_band_transfer_v2 import run


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.delenv("ADAIR_DRY_RUN", raising=False)
    monkeypatch.delenv("ADAIR_ARMS", raising=False)
    train = tmp_path / "data/Train"
    lists = train.parent / "lists"
    for folder in ("Denoise", "Derain/rainy", "Derain/gt", "Dehaze/synthetic", "Dehaze/original", "Deblur/blur", "Deblur/sharp", "Enhance/low", "Enhance/gt"):
        (train / folder).mkdir(parents=True)
    for name in ("noisy/denoise.txt", "rainy/rainTrain.txt", "hazy/hazy_outside.txt"):
        path = lists / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("example.png\n")
    ckpt = tmp_path / "official.ckpt"
    ckpt.write_bytes(b"placeholder")
    args = run.parser().parse_args(["--train-root", str(train), "--init-ckpt", str(ckpt)])
    return args, run.recipe(args)


def test_default_recipe_and_explicit_portable_paths(setup):
    args, cfg = setup
    argv = run.command(args, cfg, "proposal")
    assert args.arms == ["proposal"] and args.epochs == 20
    assert cfg["schedule"] == "cosine" and cfg["backbone_scope"] == "decoder_latent"
    assert cfg["tasks"] == ["denoise_25", "derain", "dehaze", "deblur", "enhance"]
    for flag in ("--data-file-dir", "--denoise-dir", "--derain-dir", "--dehaze-dir", "--gopro-dir", "--enhance-dir"):
        assert Path(argv[argv.index(flag) + 1]).is_absolute()
        assert argv[argv.index(flag) + 1].endswith("/")
    assert args.samples_per_epoch // args.batch_size == 1536
    assert args.samples_per_epoch // (args.batch_size * args.accumulate_grad_batches) == 384


def test_resume_uses_native_checkpoint_not_init(setup):
    args, cfg = setup
    args.resume = True
    argv = run.command(args, cfg, "proposal")
    assert "--resume" in argv and "--init-backbone" not in argv
    assert "--reference-backbone" in argv
    assert argv[-1].endswith("/last.ckpt")


@pytest.mark.parametrize("change", [dict(epochs=0), dict(patch_size=191), dict(new_module_lr=float("nan")),
                                   dict(samples_per_epoch=3073), dict(tag="../bad"), dict(arms=["proposal", "proposal"])])
def test_invalid_recipe_is_rejected(setup, change):
    args, _ = setup
    for name, value in change.items():
        setattr(args, name, value)
    with pytest.raises(ValueError):
        run.recipe(args)


def test_existing_run_refuses_overwrite_and_checks_resume(setup, tmp_path, monkeypatch):
    args, cfg = setup
    monkeypatch.setattr(run, "ROOT", tmp_path)
    record = run.check_existing(args, cfg, "proposal")
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(cfg, arm="proposal")))
    with pytest.raises(RuntimeError, match="already exists"):
        run.check_existing(args, cfg, "proposal")
    args.resume = True
    with pytest.raises(FileNotFoundError, match="resume checkpoint"):
        run.check_existing(args, cfg, "proposal")
    ckpt = tmp_path / "experiment_checkpoints" / run.run_name(args, "proposal") / "last.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"test")
    assert run.check_existing(args, cfg, "proposal") == record
    with pytest.raises(RuntimeError, match="recipe missing/changed"):
        run.check_existing(args, dict(cfg, lr=1e-3), "proposal")


def test_dry_run_does_not_launch_or_write(setup, tmp_path, monkeypatch):
    args, cfg = setup
    args.dry_run = True
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "parser", lambda: type("Parser", (), {"parse_args": lambda self: args})())
    monkeypatch.setattr(run, "recipe", lambda options: cfg)
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **kw: pytest.fail("Dry run launched a subprocess"))
    run.main()
    assert not (tmp_path / "experiment_results").exists()
    assert not (tmp_path / ".fre_replace_v2.lock").exists()


def test_missing_server_data_is_not_silently_replaced(setup, tmp_path):
    args, _ = setup
    args.train_root = tmp_path / "missing-data"
    with pytest.raises(FileNotFoundError):
        run.recipe(args)
