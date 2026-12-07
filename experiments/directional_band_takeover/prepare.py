"""Reuse an audited pre-training preparation, or run the unchanged bounded fit."""
import fcntl
import json
from pathlib import Path

import torch

from experiments.directional_band_recovery.prepare import _prepare
from experiments.directional_band_recovery.model import AdaIR
from experiments.band_channel_recovery.prepare import save
from experiments.cross_band_kernel.run import verify_recipe
from experiments.coherent_band_recovery.training import identity
from train_experiment import load_model_weights
from utils.evaluation_progress import atomic_json, file_digest
from .run import directories

COMPATIBILITY = ('arm', 'depth', 'source_sha256', 'seed', 'train_root', 'lists_root',
    'lists_sha256', 'tasks', 'sampling', 'validation_fraction', 'patch_size',
    'batch_size', 'accumulate', 'precision', 'fit_updates', 'fit_lr', 'fit_eval_interval')


def checked_upstream(path, cfg):
    path = Path(path).resolve(strict=True)
    report_path = path.parent / 'report.json'
    config_path = path.parent.parent / 'configuration.json'
    old_cfg, report = json.loads(config_path.read_text()), json.loads(report_path.read_text())
    verify_recipe(old_cfg)
    if old_cfg.get('study') != 'directional_band_recovery':
        raise RuntimeError('Only the original directional-band PREPARATION can be reused')
    for key in COMPATIBILITY:
        if old_cfg.get(key) != cfg.get(key):
            raise RuntimeError('Prepared initialization differs: ' + key)
    digest = file_digest(path)
    if (not report.get('complete') or report.get('preparation_signature') != identity(old_cfg)
            or report.get('prepared_sha256') != digest):
        raise RuntimeError('Unfinished/changed source preparation')
    # Never use trained last/best as a matched migration initialization.
    payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    if (not payload.get('preparation_only') or payload.get('preparation_signature') != identity(old_cfg)
            or 'optimizer_states' in payload):
        raise RuntimeError('Expected PRE-training prepared.pt, not a trained checkpoint')
    return path, old_cfg, report


def verified_prepared(cfg):
    directory = directories(cfg)[0] / 'preparation'
    path, report_path = directory / 'prepared.pt', directory / 'report.json'
    if not report_path.exists():
        raise RuntimeError('Missing completed takeover preparation')
    record = json.loads(report_path.read_text())
    if (record.get('preparation_signature') != identity(cfg) or not record.get('complete')
            or not path.exists() or file_digest(path) != record.get('prepared_sha256')):
        raise RuntimeError('Incomplete/changed preparation; no silent restart')
    return path


def prepare(cfg):
    directory = directories(cfg)[0] / 'preparation'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / 'report.json').exists():
            return verified_prepared(cfg)
        if (directory / 'prepared.pt').exists():
            raise RuntimeError('Unrecognized preparation; choose a fresh tag')
        if not cfg.get('prepared_from'):
            return _prepare(cfg, directory)
        path, old_cfg, report = checked_upstream(cfg['prepared_from'], cfg)
        if (file_digest(path) != cfg['prepared_from_sha256'] or
                identity(old_cfg) != cfg['prepared_from_recipe_sha256']):
            raise RuntimeError('Pinned source preparation changed')
        # State tensors are copied EXACTLY; only recipe metadata is rewritten.
        model = AdaIR(configuration='directional_band_recovery_' + cfg['arm'])
        model.load_state_dict(load_model_weights(path), strict=True)
        output = directory / 'prepared.pt'
        save(output, model, preparation_signature=identity(cfg),
             selected_fit_update=report['selected_fit_update'])
        atomic_json(directory / 'report.json', dict(report, preparation_signature=identity(cfg),
            prepared_sha256=file_digest(output), upstream_path=str(path),
            upstream_sha256=cfg['prepared_from_sha256'],
            upstream_recipe_sha256=identity(old_cfg), reused_exact_model_tensors=True,
            note='Reused completed PRE-training preparation; no optimizer state or formal updates'))
        return output
