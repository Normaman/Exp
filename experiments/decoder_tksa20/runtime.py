from pathlib import Path
from experiments.multiscale_tksa.runtime import source_digest as parent_digest,training_data_digest
from utils.evaluation_progress import protocol_digest,file_digest

ROOT=Path(__file__).resolve().parents[2]
VARIANTS={'all':'cart_ablation_decoder_tksa20_all'}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        if MODEL_MODULES.get(variant) not in (None,'experiments.decoder_tksa20.model'):raise RuntimeError('Variant collision')
        MODEL_MODULES[variant]='experiments.decoder_tksa20.model'


def source_digest():
    paths=[*sorted(Path(__file__).parent.glob('*.py')),ROOT/'scripts/run_decoder_all_tksa.sh',ROOT/'scripts/evaluate_decoder_all_tksa.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in paths]))
