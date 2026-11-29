from pathlib import Path
from experiments.star_encoder.runtime import source_digest as parent_digest, training_data_digest
from utils.evaluation_progress import protocol_digest, file_digest
from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm:'cart_ablation_star_encoder_transfer_'+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        if MODEL_MODULES.get(variant) not in (None,'experiments.star_encoder_transfer.model'):
            raise RuntimeError('Transfer variant collision')
        MODEL_MODULES[variant] = 'experiments.star_encoder_transfer.model'


def source_digest():
    files = [*sorted(Path(__file__).parent.glob('*.py')),ROOT/'scripts/run_star_encoder_transfer.sh',
             ROOT/'scripts/evaluate_star_encoder_transfer.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))
