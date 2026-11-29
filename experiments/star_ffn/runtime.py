from pathlib import Path
from experiments.structure_matching.runtime import source_digest as parent_digest, training_data_digest
from utils.evaluation_progress import protocol_digest, file_digest
from .model import ARMS

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm:'cart_ablation_star_ffn_'+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        old = MODEL_MODULES.get(variant)
        if old not in (None,'experiments.star_ffn.model'):
            raise RuntimeError(variant)
        MODEL_MODULES[variant] = 'experiments.star_ffn.model'


def source_digest():
    paths = [*sorted(Path(__file__).parent.glob('*.py')),
        ROOT/'scripts/run_star_ffn.sh', ROOT/'scripts/evaluate_star_ffn.sh',
        ROOT/'experiments/value_source/run.py', ROOT/'experiments/value_source_resume.py',
        ROOT/'experiments/reference_recovery_fast/callbacks.py',
        *sorted((ROOT/'third_party/starir_reference').iterdir())]
    return protocol_digest(dict(parent=parent_digest(),
        files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in paths if p.is_file()]))
