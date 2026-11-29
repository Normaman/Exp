"""Read-only checks for the independent higher-adaptation launcher."""

import os
from pathlib import Path
import shlex
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_official_msfn_adapt_study.sh"


def launcher_args(*extra):
    # Replace Python with echo: check shell argument forwarding without any training.
    result = subprocess.run(
        ["bash", str(SCRIPT), *extra], cwd="/", check=True, text=True,
        capture_output=True, env={**os.environ, "CART_PYTHON": "/bin/echo"},
    )
    argv = shlex.split(result.stdout)
    assert argv[:2] == ["-m", "experiments.official_msfn.run"]
    return argv[2:]


def test_adapt_launcher_separate_tag_and_all_three_matched_arms():
    from experiments.official_msfn import run

    args = run.parser().parse_args(launcher_args("--dry-run"))
    conservative = run.parser().parse_args([])
    assert args.tag == "official-msfn-v1-b2-adapt-30ep"
    assert args.tag != conservative.tag
    assert args.dry_run
    assert args.arms == ["control", "single", "multi"]
    assert args.backbone_lr == 2e-6
    assert args.lr == 5e-6
    assert args.replacement_lr == conservative.replacement_lr == 5e-5
    assert args.epochs == 30
    for field in ("batch_size", "sampling_strategy", "warmup_updates",
                  "lr_start_factor", "lr_min_factor", "init_official", "tasks"):
        assert getattr(args, field) == getattr(conservative, field)
    for arm in args.arms:
        command = run.train_command(args, dict(arm=arm, run_name=f"test-{arm}"))
        value = lambda option: command[command.index(option) + 1]
        assert float(value("--cart-backbone-lr")) == pytest.approx(2e-6)
        assert float(value("--lr")) == pytest.approx(5e-6)
        assert float(value("--new-module-lr")) == pytest.approx(5e-5)
        assert value("--init-backbone") == "ckpt/adair5d.ckpt"
        assert "--resume" not in command
        assert value("--cart-backbone-scope") == "decoder_latent"
        assert value("--cart-train-scope") == "frequency"
        assert value("--epochs") == "30"


def test_30_epoch_budget_stretches_decay_instead_of_reusing_15_epoch_schedule():
    from experiments.official_msfn import run
    from experiments.official_msfn.train import lr_factor

    args = run.parser().parse_args(launcher_args())
    total = args.epochs * 384
    assert total == 11520
    factor = lambda step: lr_factor(step, total, args.warmup_updates,
                                   args.lr_start_factor, args.lr_min_factor)
    assert factor(0) == pytest.approx(.1)
    assert factor(384) == pytest.approx(1.)
    assert factor(15 * 384) > .5
    assert factor(total) == pytest.approx(.1)


def test_adapt_launcher_forwards_cli_options():
    from experiments.official_msfn import run

    args = run.parser().parse_args(launcher_args("--phase", "report", "--tag", "adapt-custom"))
    assert args.phase == "report"
    assert args.tag == "adapt-custom"
