from pathlib import Path
from experiments.highres_structure.runtime import source_digest as parent_digest, training_data_digest
from utils.evaluation_progress import protocol_digest, file_digest
from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm:'cart_ablation_highres_star_'+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        old = MODEL_MODULES.get(variant)
        if old not in (None,'experiments.highres_star.model'):
            raise RuntimeError(variant)
        MODEL_MODULES[variant] = 'experiments.highres_star.model'


def source_digest():
    paths = [*sorted(Path(__file__).parent.glob('*.py')),
        ROOT/'scripts/run_highres_star.sh', ROOT/'scripts/evaluate_highres_star.sh',
        ROOT/'experiments/value_source/run.py', ROOT/'experiments/value_source_resume.py',
        ROOT/'experiments/reference_recovery_fast/callbacks.py',
        *sorted((ROOT/'experiments/multiscale_encoder').glob('*.py')),
        *sorted((ROOT/'third_party/starir_reference').iterdir())]
    return protocol_digest(dict(parent=parent_digest(),
        files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in paths if p.is_file()]))
