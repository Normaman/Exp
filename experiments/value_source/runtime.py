from pathlib import Path
from experiments.structure_matching.runtime import source_digest as parent_digest, training_data_digest
from utils.evaluation_progress import protocol_digest, file_digest
from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm: 'cart_ablation_value_source_' + arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        old = MODEL_MODULES.get(variant)
        if old not in (None, 'experiments.value_source.model'):
            raise RuntimeError(variant)
        MODEL_MODULES[variant] = 'experiments.value_source.model'


def source_digest():
    paths = [*sorted(Path(__file__).parent.glob('*.py')),
             ROOT/'scripts/run_value_source.sh', ROOT/'scripts/evaluate_value_source.sh',
             ROOT/'experiments/reference_recovery/operators.py',
             ROOT/'experiments/reference_recovery_fast/cache.py',
             ROOT/'experiments/reference_recovery_fast/execution.py',
             ROOT/'experiments/reference_recovery_fast/callbacks.py']
    return protocol_digest(dict(parent=parent_digest(),
        files=[(str(path.relative_to(ROOT)), file_digest(path)) for path in paths]))
