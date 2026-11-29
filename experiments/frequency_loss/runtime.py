from pathlib import Path
from experiments.select_star_encoder_transfer import source_digest as parent_digest
from experiments.star_encoder.runtime import training_data_digest
from experiments.star_encoder_transfer.runtime import register
from utils.evaluation_progress import protocol_digest,file_digest
from .losses import ARMS

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm:'cart_ablation_star_encoder_transfer_l2_joint' for arm in ARMS}
DEFAULT_SOURCE = ROOT/'experiment_checkpoints/star-transfer-selected-v1-l2_joint-40-seed20261013/best-balanced-024-0.2319.ckpt'


def source_digest():
    files = [*sorted(Path(__file__).parent.glob('*.py')),ROOT/'scripts/run_frequency_loss.sh',
             ROOT/'scripts/evaluate_frequency_loss.sh',ROOT/'experiments/star_encoder_startup_fix.py']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))


def paths(cfg):
    root = Path(cfg['report_directory'])
    return root,Path(cfg['source_checkpoint']),root/'initialization.json',root/'unused-fitting.pt'


def check_initialization(cfg):
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Loss study source checkpoint changed')
    from .calibrate import load_calibration
    load_calibration(cfg)
    return True
