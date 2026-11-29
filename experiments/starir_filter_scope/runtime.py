import json
import os
from pathlib import Path

from utils.evaluation_progress import file_digest, protocol_digest, atomic_json
from experiments.starir_local_frequency.runtime import data_digest


ROOT = Path(__file__).resolve().parents[2]


def source_digest():
    files = [*sorted(Path(__file__).parent.glob("*.py")),
             *sorted((ROOT / "experiments/starir_conditional_filter").glob("*.py")),
             *sorted((ROOT / "experiments/starir_local_frequency").glob("*.py")),
             ROOT / "third_party/starir_reference/official_all_in_one_model.py",
             ROOT / "third_party/starir_reference/provenance.json",
             ROOT / "utils/dataset_utils.py", ROOT / "utils/evaluation_progress.py",
             ROOT / "experiments/official_msfn/data.py", ROOT / "experiments/multiscale_tksa/data.py",
             ROOT / "experiments/star_encoder/data.py", ROOT / "evaluate_experiment.py",
             ROOT / "scripts/run_starir_filter_scope.sh",
             ROOT / "scripts/evaluate_starir_filter_scope.sh"]
    return protocol_digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in files])


def seal(cfg):
    return dict(cfg, fingerprint=protocol_digest(cfg))


def check(cfg, training=True):
    if cfg["fingerprint"] != protocol_digest({k: v for k, v in cfg.items() if k != "fingerprint"}):
        raise RuntimeError("Configuration integrity failure")
    if cfg["source_sha256"] != source_digest():
        raise RuntimeError("Study source changed; use a new tag")
    if training and (cfg["data_sha256"] != data_digest(cfg)
                     or file_digest(cfg["init_starir"]) != cfg["init_sha256"]):
        raise RuntimeError("Training data or official initialization changed")


def save_configuration(path, cfg):
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise RuntimeError(f"Changed recipe: {path}; use a new tag")
    else:
        atomic_json(path, cfg)


def ensure_idle():
    busy = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            if (p / "cwd").resolve() != ROOT:
                continue
            args = (p / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (OSError, RuntimeError):
            continue
        if args and "python" in args[0] and any(
            a.endswith((".train", ".evaluate", "train_experiment.py", "evaluate_experiment.py"))
            or a == "experiments.evaluate_official_starir" for a in args
        ):
            busy.append((p.name, " ".join(args)))
    if busy:
        raise RuntimeError(f"Project training/evaluation still running; no process stopped: {busy}")
