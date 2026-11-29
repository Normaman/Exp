from pathlib import Path
from experiments.context_spatial.runtime import source_digest as parent_digest, training_data_digest
from utils.evaluation_progress import protocol_digest,file_digest
from .model import ARMS

ROOT=Path(__file__).resolve().parents[2]
VARIANTS={arm:'cart_ablation_structure_matching_'+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        old=MODEL_MODULES.get(variant)
        if old not in (None,'experiments.structure_matching.model'):raise RuntimeError(variant)
        MODEL_MODULES[variant]='experiments.structure_matching.model'


def source_digest():
    files=[*sorted(Path(__file__).parent.glob('*.py')),ROOT/'scripts/run_structure_matching.sh',
           ROOT/'scripts/evaluate_structure_matching.sh',ROOT/'experiments/training_reports.py']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))
