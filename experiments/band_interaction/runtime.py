from pathlib import Path
from experiments.spatial_frequency.runtime import source_digest as parent_digest, training_data_digest
from utils.evaluation_progress import protocol_digest, file_digest
from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm: 'cart_ablation_band_interaction_'+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        if MODEL_MODULES.get(variant) not in (None, 'experiments.band_interaction.model'):
            raise RuntimeError('Variant collision')
        MODEL_MODULES[variant] = 'experiments.band_interaction.model'


def source_digest():
    files = [*sorted(Path(__file__).parent.glob('*.py')),
             ROOT/'scripts/run_band_interaction.sh', ROOT/'scripts/evaluate_band_interaction.sh']
    return protocol_digest(dict(parent=parent_digest(), files=[(str(p.relative_to(ROOT)), file_digest(p)) for p in files]))
