from pathlib import Path
from experiments.soft_tksa.runtime import source_digest as parent_digest, training_data_digest
from utils.evaluation_progress import protocol_digest, file_digest
from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm: 'cart_ablation_star_encoder_'+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        if MODEL_MODULES.get(variant) not in (None, 'experiments.star_encoder.model'):
            raise RuntimeError('Model registration collision')
        MODEL_MODULES[variant] = 'experiments.star_encoder.model'


def source_digest():
    files = [*sorted(Path(__file__).parent.glob('*.py')),
             ROOT/'scripts/run_star_encoder.sh', ROOT/'scripts/evaluate_star_encoder.sh',
             ROOT/'experiments/context_spatial/train.py', ROOT/'experiments/reference_recovery_fast/callbacks.py',
             ROOT/'experiments/invariant_encoder/metrics.py',
             *sorted((ROOT/'third_party/starir_reference').glob('*'))]
    return protocol_digest(dict(parent=parent_digest(), files=[(str(p.relative_to(ROOT)), file_digest(p))
                                                               for p in files if p.is_file()]))
