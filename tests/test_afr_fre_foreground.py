from pathlib import Path
import shlex

from experiments.afr_fre import foreground


def test_terminal_wrapper_preserves_quoted_command_and_appends_logs(monkeypatch):
    monkeypatch.setattr(foreground.shutil, "which", lambda name: "/usr/bin/script")
    command = ["/some path/python", "-m", "experiments.afr_fre.train", "--config", "/a b/config.json", "--resume"]
    result = foreground.terminal_command(command, Path("/a b/console.log"))
    assert result[:5] == ["/usr/bin/script", "--quiet", "--flush", "--return", "--append"]
    assert result[-1] == "/a b/console.log"
    assert shlex.split(result[result.index("--command") + 1]) == command
    assert "nohup" not in result and "tee" not in result


def test_missing_pty_utility_falls_back_to_inherited_terminal(monkeypatch):
    monkeypatch.setattr(foreground.shutil, "which", lambda name: None)
    command = ["python", "-m", "experiments.afr_fre.train"]
    assert foreground.terminal_command(command, Path("console.log")) == command


def test_server_preset_is_foreground_50_epochs():
    script = (Path(__file__).resolve().parents[1] / "scripts/run_afr_fre_server.sh").read_text()
    assert "-m experiments.afr_fre.foreground" in script
    assert "--epochs 50" in script
    assert "--batch-size 4 --accumulate-grad-batches 2" in script


def test_display_wrapper_does_not_change_pinned_training_sources():
    from experiments.afr_fre.run import SOURCES
    assert "experiments/afr_fre/foreground.py" not in SOURCES
    assert "experiments/afr_fre/train.py" in SOURCES
    assert "experiments/afr_fre/operators.py" in SOURCES
