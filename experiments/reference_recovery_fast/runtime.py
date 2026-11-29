from pathlib import Path
from experiments.reference_recovery.runtime import ROOT,source_digest as original_digest,training_data_digest
from utils.evaluation_progress import file_digest,protocol_digest


def execution_digest():
    names=('engine.py','cache.py','execution.py','construct.py')
    return protocol_digest(dict(original=original_digest(),
        files=[(name,file_digest(Path(__file__).parent/name)) for name in names]))


def implementation_digest():
    paths=[*sorted(Path(__file__).parent.glob('*.py')),ROOT/'scripts/resume_reference_recovery_fast.sh',
           ROOT/'scripts/evaluate_reference_recovery_fast.sh']
    return protocol_digest([(str(p.relative_to(ROOT)),file_digest(p)) for p in paths])
