"""Foreground resume: isolated paired benchmark exits before trainer CUDA init."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import torch

from experiments.afr_fre.foreground import terminal_command
from experiments.cross_band_kernel.run import verify_recipe
from experiments.deformable_band_reparam.run import ROOT, directories
from experiments.deformable_band_reparam_fast.resume import inspect_checkpoint
from experiments.local_band_transfer_v2.run import check_gpu_idle
from utils.evaluation_progress import file_digest
from .protocol import validate_previous, validate_selection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--total-epochs', type=int, help='TOTAL including completed epochs, not additional epochs')
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--timed', type=int, default=5)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--benchmark-only', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    os.chdir(ROOT)
    config = args.config.resolve()
    cfg = json.loads(config.read_text())
    verify_recipe(cfg)
    results, weights = directories(cfg)
    last = weights / 'last.ckpt'
    payload = torch.load(last, map_location='cpu', weights_only=False, mmap=True)
    completed = inspect_checkpoint(cfg, payload)
    previous = payload.get('deformable_band_reparam_fast_v2') or payload.get('deformable_band_reparam_fast')
    total = args.total_epochs if args.total_epochs is not None else (previous or {}).get('total_epochs', cfg['epochs'])
    validate_previous(payload, total)
    if total <= completed and not args.benchmark_only:
        raise RuntimeError(f'Already completed{completed}; choose a larger TOTAL limit')
    if cfg['batch_size'] * cfg['accumulate'] != 8 or cfg['updates_per_epoch'] != cfg['samples_per_epoch'] // 8:
        raise RuntimeError('Unexpected batch/update budget')
    if args.warmup < 2 or args.timed < 5 or args.rounds < 2:
        raise ValueError('Require warmup>=2, timed>=5, rounds>=2')
    selection_path = results / 'fast_runtime_selection_v2.json'
    command = [sys.executable, '-u', '-m', 'experiments.deformable_band_reparam_fast_v2.resume',
        '--config', str(config), '--selection', str(selection_path), '--total-epochs', str(total)]
    print(f'Completed{completed} epochs/{payload["global_step"]} updates; next epoch{completed + 1}; TOTAL{total}.', flush=True)
    print(f'SAME batch{cfg["batch_size"]} x accumulate{cfg["accumulate"]}; '
        f'{cfg["updates_per_epoch"]} updates/epoch; constant LRs; FULL optimizer resume.', flush=True)
    print('First-use benchmark: disposable real-data AdamW updates, isolated child, >=5% gain in BOTH rounds or NATIVE fallback.', flush=True)
    print(shlex.join(command), flush=True)
    del payload
    if args.dry_run:
        return
    if not args.benchmark_only and (not sys.stdin.isatty() or not sys.stdout.isatty()):
        raise RuntimeError('Run directly in terminal; no nohup/pipes/background formal training')
    with (ROOT / '.deformable_band_reparam.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_gpu_idle()
        digest = file_digest(last)
        if selection_path.exists():
            record = json.loads(selection_path.read_text())
            validate_selection(cfg, record)
            if previous is not None and previous['runtime'].get('version') == 2:
                if previous['runtime'] != record['runtime']:
                    raise RuntimeError('Saved V2 runtime mismatch')
            elif record['benchmark_checkpoint_sha256'] != digest:
                raise RuntimeError('Selection measured another checkpoint; archive stale V2 selection before remeasuring')
        else:
            if previous is not None and previous['runtime'].get('version') == 2:
                raise RuntimeError('Pinned V2 selection missing; recover the record before resuming')
            benchmark = [sys.executable, '-u', '-m', 'experiments.deformable_band_reparam_fast_v2.benchmark',
                '--config', str(config), '--output', str(selection_path), '--total-epochs', str(total),
                '--warmup', str(args.warmup), '--timed', str(args.timed), '--rounds', str(args.rounds)]
            # Parent performs CPU checks ONLY: no retained CUDA context after timing.
            subprocess.run(terminal_command(benchmark, results / 'fast_benchmark_v2.log'), cwd=ROOT, check=True)
            record = json.loads(selection_path.read_text())
            validate_selection(cfg, record)
        if file_digest(last) != digest:
            raise RuntimeError('last.ckpt changed during preparation')
        print('Selected V2 runtime: ' + json.dumps(record['selected']) + '; ' + record['reason'], flush=True)
        if args.benchmark_only:
            print('Benchmark complete. Temporary probe updates discarded; NO formal training started.', flush=True)
            return
        try:
            subprocess.run(terminal_command(command, results / 'console.log'), cwd=ROOT, check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.returncode) from None
        except KeyboardInterrupt:
            raise SystemExit(130) from None


if __name__ == '__main__':
    main()
