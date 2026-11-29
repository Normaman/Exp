"""Resume the newest complete value-source snapshot, without editing pinned code.

A validation-best snapshot can be newer than last.ckpt if the process exits
between the two saves. Load that native Lightning snapshot in full: do not
copy weights into last, rewrite loop counters, or discard Adam/scheduler state.
"""
import json
import math
from pathlib import Path
import sys

import torch

from experiments.value_source import run as parent
from utils.evaluation_progress import atomic_json, file_digest

UPDATES_PER_EPOCH = 384
BATCHES_PER_EPOCH = 1536
VALIDATION_CASES = 570


def completed_epoch(payload, cfg):
    hp = payload.get('hyper_parameters', {})
    if hp.get('study_configuration') != cfg or hp.get('value_source_version') != 1:
        raise RuntimeError('Snapshot configuration/version differs from this study')
    epoch = payload.get('epoch')
    if type(epoch) is not int or not 0 <= epoch < cfg['epochs']:
        raise RuntimeError('Invalid saved epoch')
    completed = epoch + 1
    step = completed * UPDATES_PER_EPOCH
    if payload.get('global_step') != step or payload.get('context_spatial_optimizer_steps') != dict(attempted=step, successful=step):
        raise RuntimeError('Snapshot is not a complete finite-update epoch')
    if len(payload.get('optimizer_states', [])) != 1 or len(payload.get('lr_schedulers', [])) != 1:
        raise RuntimeError('Missing optimizer or scheduler state')
    optimizer = payload['optimizer_states'][0]
    expected = dict(frequency_shared=cfg['lr'], new_modules=cfg['new_module_lr'], main_backbone=cfg['backbone_lr'])
    if [g.get('name') for g in optimizer['param_groups']] != list(expected):
        raise RuntimeError('Optimizer parameter group order differs')
    for group in optimizer['param_groups']:
        if not math.isclose(group['lr'], expected[group['name']], rel_tol=1e-8):
            raise RuntimeError('Snapshot learning rates differ')
    if not optimizer.get('state') or payload['lr_schedulers'][0]['last_epoch'] != step:
        raise RuntimeError('Optimizer moments or scheduler progress missing')
    fit = payload['loops']['fit_loop']
    for key, count in [('epoch_loop.batch_progress', BATCHES_PER_EPOCH),
                       ('epoch_loop.val_loop.batch_progress', VALIDATION_CASES)]:
        progress = fit[key]
        if not progress['is_last_batch'] or any(progress['current'][part] != count
                for part in ('ready', 'started', 'processed', 'completed')):
            raise RuntimeError('Snapshot training or validation loop is incomplete')
    groups = fit['epoch_progress']
    for scope in ('current', 'total'):
        progress = groups[scope]
        # A best save runs at validation end, before the final train-epoch
        # hooks; rolling last is saved after processed increments. Lightning
        # natively handles both stages. Do not manufacture completed counters.
        if (progress['ready'] != completed or progress['started'] != completed
                or progress['processed'] not in (epoch, completed)
                or progress['completed'] not in (epoch, completed)):
            raise RuntimeError('Unsupported epoch-loop save stage')
    return completed


def validate_best_bookkeeping(payload, directory):
    states = [state for state in payload.get('callbacks', {}).values() if state.get('monitor') == 'val_score']
    if len(states) != 1:
        raise RuntimeError('Expected one saved validation-best callback')
    state = states[0]
    path = Path(state.get('best_model_path', '')).resolve()
    files = list(directory.glob('best-balanced-*.ckpt'))
    if (not path.is_file() or path.parent != directory.resolve() or len(files) != 1
            or files[0].resolve() != path):
        raise RuntimeError('Newest snapshot does not reference the surviving balanced best')
    models = state.get('best_k_models', {})
    if {Path(key).resolve() for key in models} != {path}:
        raise RuntimeError('Invalid saved best-model map')
    score = state.get('best_model_score')
    if score is None or not math.isfinite(float(score)) or float(next(iter(models.values()))) != float(score):
        raise RuntimeError('Invalid saved best-model score')


def select_checkpoint(cfg, directory):
    directory = Path(directory)
    last = directory/'last.ckpt'
    best = list(directory.glob('best-balanced-*.ckpt'))
    if len(best) > 1:
        raise RuntimeError(f'Multiple balanced bests: {directory}')
    paths = ([last] if last.is_file() else []) + best
    if not paths:
        if (directory/'training_complete.json').exists() or list(directory.glob('*.ckpt')):
            raise RuntimeError(f'No supported complete snapshot: {directory}')
        return None, False, None
    candidates = []
    for path in paths:
        payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        epoch = completed_epoch(payload, cfg)
        candidates.append((epoch, path == last, path, payload))
    epoch, _, path, payload = max(candidates, key=lambda row: row[:2])
    validate_best_bookkeeping(payload, directory)
    done = directory/'training_complete.json'
    if done.exists():
        record = json.loads(done.read_text())
        if epoch != cfg['epochs'] or record.get('completed_epochs') != epoch:
            raise RuntimeError('Completion marker disagrees with snapshots')
    details = dict(selected=str(path.resolve()), completed_epochs=epoch,
        global_step=payload['global_step'], resume_next_epoch=epoch+1,
        reason='newest complete snapshot; prefer rolling last on ties',
        learning_rates={g['name']:g['lr'] for g in payload['optimizer_states'][0]['param_groups']},
        optimizer_scheduler_and_loops='restored natively; no checkpoint fields rewritten')
    return path, epoch == cfg['epochs'], details


def main():
    dry_run = '--dry-run' in sys.argv
    previous = parent.checkpoint_status
    def status(cfg, directory):
        path, complete, details = select_checkpoint(cfg, directory)
        if details:
            print(f'Resume {cfg["arm"]}: {Path(path).name}; completed epoch '
                  f'{details["completed_epochs"]}, optimizer step {details["global_step"]}; '
                  f'next epoch {details["resume_next_epoch"]}.', flush=True)
            if not dry_run:
                digest = file_digest(path)
                target = Path(cfg['report_directory'])/f'resume-selection-{details["global_step"]}-{digest[:12]}.json'
                details.update(checkpoint_sha256=digest, study_fingerprint=cfg['study_fingerprint'])
                if target.exists() and json.loads(target.read_text()) != details:
                    raise RuntimeError('Existing resume audit differs')
                if not target.exists():
                    atomic_json(target, details)
        return path, complete
    parent.checkpoint_status = status
    try:
        parent.main()
    finally:
        parent.checkpoint_status = previous


if __name__ == '__main__':
    main()
