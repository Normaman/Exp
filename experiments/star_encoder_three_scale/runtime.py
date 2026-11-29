from pathlib import Path
from experiments.star_encoder_transfer.runtime import source_digest as parent_digest
from experiments.star_encoder.runtime import training_data_digest
from utils.evaluation_progress import protocol_digest, file_digest

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {'star':'cart_ablation_star_encoder_three_scale_star'}


def register():
    from utils.model_factory import MODEL_MODULES
    module = 'experiments.star_encoder_three_scale.model'
    for variant in VARIANTS.values():
        if MODEL_MODULES.get(variant) not in (None,module):
            raise RuntimeError('Three-scale model registration collision')
        MODEL_MODULES[variant] = module


def source_digest():
    files = [*sorted(Path(__file__).parent.glob('*.py')),
             ROOT/'scripts/run_three_scale_star_encoder.sh',ROOT/'scripts/evaluate_three_scale_star_encoder.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))
