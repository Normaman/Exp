from pathlib import Path
from experiments.soft_tksa.runtime import source_digest as parent_digest,training_data_digest
from utils.evaluation_progress import protocol_digest,file_digest
from .model import ARMS

ROOT=Path(__file__).resolve().parents[2]
VARIANTS={arm:'cart_ablation_multiscale_tksa_'+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for value in VARIANTS.values():
        if MODEL_MODULES.get(value) not in (None,'experiments.multiscale_tksa.model'):raise RuntimeError('Variant collision')
        MODEL_MODULES[value]='experiments.multiscale_tksa.model'


def source_digest():
    paths=[*sorted(Path(__file__).parent.glob('*.py')),ROOT/'scripts/run_multiscale_tksa.sh',
           ROOT/'scripts/evaluate_multiscale_tksa.sh',ROOT/'experiments/reference_recovery_fast/callbacks.py',
           ROOT/'experiments/value_source_resume.py']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in paths]))
