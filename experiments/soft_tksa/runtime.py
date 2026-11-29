from pathlib import Path

from experiments.sparse_attention.runtime import ROOT, source_digest as parent_digest, training_data_digest
from utils.evaluation_progress import protocol_digest, file_digest

VARIANTS = {arm: 'cart_ablation_soft_tksa_' + arm for arm in ('soft','control')}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        old = MODEL_MODULES.get(variant)
        if old is not None and old != 'experiments.soft_tksa.model':
            raise RuntimeError('Variant already registered elsewhere')
        MODEL_MODULES[variant] = 'experiments.soft_tksa.model'


def source_digest():
    files = [*sorted(Path(__file__).parent.glob('*.py')),
             ROOT/'experiments/training_reports.py', ROOT/'scripts/run_soft_tksa.sh']
    return protocol_digest(dict(parent=parent_digest(),
        files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))
