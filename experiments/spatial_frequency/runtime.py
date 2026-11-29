from pathlib import Path
from experiments.multiscale_tksa.runtime import source_digest as parent_digest,training_data_digest
from utils.evaluation_progress import protocol_digest,file_digest
from .model import ARMS

ROOT=Path(__file__).resolve().parents[2]
VARIANTS={arm:'cart_ablation_spatial_frequency_'+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        if MODEL_MODULES.get(variant) not in (None,'experiments.spatial_frequency.model'):raise RuntimeError('Variant collision')
        MODEL_MODULES[variant]='experiments.spatial_frequency.model'


def source_digest():
    files=[*sorted(Path(__file__).parent.glob('*.py')),ROOT/'scripts/run_spatial_frequency.sh',ROOT/'scripts/evaluate_spatial_frequency.sh',
           ROOT/'experiments/qurec_main/operators.py',ROOT/'experiments/value_source/run.py']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))
