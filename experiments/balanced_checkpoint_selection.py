"""Select checkpoints by five-task mean gain, without interrupting training.

This CPU-only companion never edits training checkpoints, optimizer state,
source fingerprints or historical validation scores. Its selected checkpoint
is a byte-for-byte copy, usable by the existing evaluator and native resume.
"""
import argparse
import fcntl
import json
import math
import os
import pickle
from pathlib import Path
import shutil
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = 'soft-tksa-extension-v1-b2-soft-40-seed20261013'
DEFAULT_CHECKPOINTS = ROOT / 'experiment_checkpoints' / RUN
DEFAULT_REPORTS = ROOT / 'experiment_results/soft_tksa_extension/soft-tksa-v1-b2-to40'
RULE = 'mean(denoise_three_sigma_mean, derain, dehaze, deblur, enhance); no gates or penalties'


def balanced_score(deltas):
    noise = [float(deltas[f'denoise_{sigma}']) for sigma in (15, 25, 50)]
    other = [float(deltas[key]) for key in ('derain', 'dehaze', 'deblur', 'enhance')]
    if not all(math.isfinite(value) for value in noise + other):
        raise ValueError('Nonfinite validation metric')
    return (sum(noise) / 3 + sum(other)) / 5


def signature(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def atomic_json(path, data):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def scan(checkpoints, reports, seen):
    import torch
    history = {}
    for path in sorted(reports.glob('validation-*.json')):
        record = json.loads(path.read_text())
        history[int(record['epoch'])] = balanced_score(record['deltas'])
    if not history:
        raise ValueError('No completed validation records')
    target = checkpoints / 'best-balanced.ckpt'
    metadata = reports / 'balanced-selection.json'
    best = None
    # Also inspect the existing selected copy: this recovers after an interruption
    # between atomic checkpoint replacement and metadata writing.
    paths = sorted(checkpoints.glob('best-macro-*.ckpt'))
    paths += [checkpoints / 'last.ckpt']
    if target.exists():
        paths.insert(0, target)
    elif metadata.exists():
        raise RuntimeError('Selection metadata exists but selected checkpoint is missing')
    if metadata.exists():
        best = json.loads(metadata.read_text())['selected']
    for source in paths:
        if not source.exists():
            continue
        before = signature(source)
        if seen.get(str(source)) == before:
            continue
        fd, filename = tempfile.mkstemp(prefix='.balanced-', suffix='.ckpt', dir=checkpoints)
        os.close(fd)
        temporary = Path(filename)
        try:
            shutil.copyfile(source, temporary)
            if signature(source) != before:
                continue  # Writer changed the source; retry next poll.
            try:
                payload = torch.load(temporary, map_location='cpu', weights_only=False, mmap=True)
            except (EOFError, OSError, RuntimeError, pickle.UnpicklingError):
                if source.name != 'last.ckpt':
                    raise
                print('last.ckpt is not yet readable; retrying on next poll.', flush=True)
                continue
            epoch = int(payload['epoch']) + 1
            cfg = payload['hyper_parameters']['joint_configuration']
            if Path(cfg['report_directory']).resolve() != reports.resolve():
                raise ValueError(f'Checkpoint belongs to a different study: {source}')
            if payload['global_step'] != epoch * 384:
                raise ValueError('Only completed-epoch checkpoints may be selected')
            del payload
            if epoch not in history:
                continue  # Validation JSON and checkpoint have not both arrived.
            score = history[epoch]
            if best is None or score > best['score'] or source == target:
                best = dict(epoch=epoch, score=score, checkpoint=str(target.resolve()))
                if source != target:
                    temporary.replace(target)
                    print(f'Balanced best updated: epoch {epoch}, mean gain {score:+.6f} dB', flush=True)
            seen[str(source)] = before
        finally:
            temporary.unlink(missing_ok=True)
    if best is None:
        raise RuntimeError('No matching completed checkpoint is available')
    historical_epoch = max(history, key=history.get)
    atomic_json(metadata, dict(rule=RULE, selected=best,
        historical_best=dict(epoch=historical_epoch, score=history[historical_epoch]),
        latest_validation_epoch=max(history),
        note='Selection is among available checkpoint files. Deleted historical weights cannot be recovered. '
             'Legacy val_score and best-macro files are retained for provenance, not used for this selection.'))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument('--reports', type=Path, default=DEFAULT_REPORTS)
    parser.add_argument('--watch', action='store_true', help='Follow each saved epoch until training completes')
    parser.add_argument('--interval', type=float, default=15.)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval must be at least one second')
    args.reports.mkdir(parents=True, exist_ok=True)
    with (args.reports / 'balanced-selection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(args.reports / 'balanced-selector-status.json',
                    dict(pid=os.getpid(), state='running', rule=RULE))
        seen = {}
        try:
            while True:
                scan(args.checkpoints, args.reports, seen)
                if not args.watch or (args.checkpoints / 'training_complete.json').exists():
                    break
                time.sleep(args.interval)
        except BaseException as error:
            atomic_json(args.reports / 'balanced-selector-status.json',
                        dict(pid=os.getpid(), state='failed', error=str(error)))
            raise
        atomic_json(args.reports / 'balanced-selector-status.json',
                    dict(pid=os.getpid(), state='finished', rule=RULE))


if __name__ == '__main__':
    main()
