"""Immutable recipes and native checkpoint validation for Fre synthesis."""
import hashlib
import json
from pathlib import Path

import torch

from .model import ARMS, VERSION

ROOT = Path(__file__).resolve().parents[2]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def code_digest():
    paths = [*sorted(Path(__file__).parent.glob('*.py')),
             *sorted((ROOT / 'experiments/fre_region').glob('*.py')),
             ROOT / 'experiments/bottleneck_afem/operators.py',
             ROOT / 'experiments/fre_region_v2/train.py',
             *[ROOT / f'experiments/conditional_aflb/{name}.py'
               for name in ('data', 'train', 'losses', 'metrics')],
             ROOT / 'net/model_original.py', ROOT / 'evaluate_experiment.py',
             ROOT / 'utils/model_factory.py']
    return digest([(str(path.relative_to(ROOT)), file_digest(path)) for path in paths])


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def check_configuration(cfg, check_code=True):
    if (cfg.get('version') != VERSION or cfg.get('arm') not in ARMS or
            cfg.get('model_variant') != 'fre_synthesis_' + cfg['arm'] or
            cfg.get('fingerprint') != digest({k: v for k, v in cfg.items() if k != 'fingerprint'})):
        raise RuntimeError('Invalid or modified Fre-synthesis recipe')
    if check_code and cfg['code_sha256'] != code_digest():
        raise RuntimeError('Experiment code changed; use a new tag instead of resuming a different implementation')


def native_checkpoint(path, check_code=True):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    cfg = payload['hyper_parameters']['study_configuration']
    check_configuration(cfg, check_code)
    if payload['hyper_parameters']['model_variant'] != cfg['model_variant']:
        raise RuntimeError('Checkpoint variant differs from its recipe')
    state = payload['state_dict']
    if (int(state.get('_fre_synthesis_version', -1)) != VERSION or
            int(state.get('_fre_synthesis_arm', -1)) != ARMS.index(cfg['arm'])):
        raise RuntimeError('Checkpoint is not a matching native Fre-synthesis arm')
    epoch = payload.get('completed_epochs', 0)
    updates_per_epoch = cfg['samples_per_epoch'] // (cfg['batch_size'] * cfg['accumulate'])
    if not 1 <= epoch <= cfg['epochs'] or payload.get('successful_updates') != epoch * updates_per_epoch:
        raise RuntimeError('Only complete-epoch checkpoints may be resumed or evaluated')
    return payload, cfg
