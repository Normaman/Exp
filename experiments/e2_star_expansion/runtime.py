from pathlib import Path
from experiments.star_encoder_transfer.runtime import source_digest as parent_digest
from experiments.star_encoder.runtime import training_data_digest
from utils.evaluation_progress import protocol_digest, file_digest
from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm:'cart_ablation_e2_star_expansion_'+arm for arm in ARMS}
DEFAULT_SOURCE = ROOT/'experiment_checkpoints/star-transfer-selected-v1-l2_joint-40-seed20261013/best-balanced-024-0.2319.ckpt'


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        if MODEL_MODULES.get(variant) not in (None, 'experiments.e2_star_expansion.model'):
            raise RuntimeError('Model registration collision')
        MODEL_MODULES[variant] = 'experiments.e2_star_expansion.model'


def source_digest():
    files = [*sorted(Path(__file__).parent.glob('*.py')),
             ROOT/'experiments/star_encoder_startup_fix.py',
             ROOT/'experiments/star_encoder_three_scale/prepare.py',
             ROOT/'scripts/run_e2_star_expansion.sh', ROOT/'scripts/evaluate_e2_star_expansion.sh']
    return protocol_digest(dict(parent=parent_digest(), files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))
