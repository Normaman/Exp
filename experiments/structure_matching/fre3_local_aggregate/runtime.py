from pathlib import Path

from experiments.context_spatial.runtime import training_data_digest
from utils.evaluation_progress import file_digest,protocol_digest
from .model import ARMS

ROOT=Path(__file__).resolve().parents[3]
VARIANTS={arm:'cart_ablation_fre3_local_aggregate_'+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        old=MODEL_MODULES.get(variant)
        if old not in (None,'experiments.structure_matching.fre3_local_aggregate.model'):
            raise RuntimeError(f'Conflicting model registration for {variant}: {old}')
        MODEL_MODULES[variant]='experiments.structure_matching.fre3_local_aggregate.model'


def source_digest():
    package=Path(__file__).parent
    files=[*sorted(package.glob('*.py')),ROOT/'scripts/run_fre3_local_aggregate.sh',
        ROOT/'experiments/structure_matching/operators.py',ROOT/'experiments/structure_matching/train.py',
        ROOT/'experiments/structure_matching/runtime.py']
    from experiments.context_spatial.runtime import source_digest as infrastructure_digest
    return protocol_digest(dict(infrastructure=infrastructure_digest(),
        files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))
