"""Immutable local recipes and native checkpoint validation."""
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
        for block in iter(lambda: stream.read(4*1024*1024), b''): result.update(block)
    return result.hexdigest()


def code_digest():
    files = [*sorted(Path(__file__).parent.glob('*.py')), ROOT/'net/model_original.py',
             ROOT/'experiments/bottleneck_afem/operators.py', ROOT/'experiments/adaptive_kernel/operators.py',
             *[ROOT/f'experiments/conditional_aflb/{name}.py' for name in ('data', 'train', 'losses', 'metrics')]]
    current = digest([(str(p.relative_to(ROOT)), file_digest(p)) for p in files])
    # Keep existing recipes valid for the exact revision that only adds a progress bar.
    aliases = json.loads(Path(__file__).with_name('compatible_code_digests.json').read_text())
    return aliases.get(current, current)


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def atomic_checkpoint(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp'); torch.save(value, temp); temp.replace(path)


def check_configuration(cfg, check_code=True):
    if (cfg.get('version') != VERSION or cfg.get('arm') not in ARMS or
        cfg.get('model_variant') != 'fre_region_'+cfg['arm'] or
        cfg.get('fingerprint') != digest({k: v for k, v in cfg.items() if k != 'fingerprint'})):
        raise RuntimeError('Invalid/changed Fre-region configuration')
    if check_code and cfg['code_sha256'] != code_digest():
        raise RuntimeError('Experiment code changed; use a fresh tag, do not silently resume a different implementation')


def native_checkpoint(path, check_code=True):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    cfg = payload['hyper_parameters']['study_configuration']
    check_configuration(cfg, check_code)
    if payload['hyper_parameters']['model_variant'] != cfg['model_variant']:
        raise RuntimeError('Checkpoint variant differs from recipe')
    state = payload['state_dict']
    if (int(state.get('_fre_region_version', -1)) != VERSION or
        int(state.get('_fre_region_arm', -1)) != ARMS.index(cfg['arm'])):
        raise RuntimeError('Checkpoint weights do not match arm/version')
    epoch = payload.get('completed_epochs', 0)
    updates_per_epoch = cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate'])
    if not 1 <= epoch <= cfg['epochs'] or payload.get('successful_updates') != epoch*updates_per_epoch:
        raise RuntimeError('Only complete finite-update epoch checkpoints may resume/evaluate')
    return payload, cfg
