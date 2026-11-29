"""Evaluate best/last independently; do not choose training checkpoints by test."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from experiments.official_msfn.run import ensure_gpu_idle
from .model import ARMS
from .operators import AUDITS
from .runtime import ROOT, check, native_checkpoint, file_digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', default='observed-detail-v1')
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--which', nargs='+', choices=('best', 'last'), default=['best', 'last'])
    p.add_argument('--intervention', choices=AUDITS, default='native')
    p.add_argument('--data-root', type=Path, default=Path('/home/ecust/project/data/test'))
    p.add_argument('--tasks', nargs='+', choices=('enhance', 'denoise', 'derain', 'dehaze', 'deblur'),
                   default=['enhance', 'denoise', 'derain', 'dehaze', 'deblur'])
    p.add_argument('--max-images', type=int, default=0, help='0 complete tests; firstN smoke only')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.max_images < 0: raise ValueError('Nonnegative image limit required')
    for arm in args.arms:
        folder = ROOT/'experiment_results/observed_detail'/args.tag/arm
        cfg = json.loads((folder/'configuration.json').read_text()); check(cfg, training=False)
        directory = ROOT/'experiment_checkpoints'/cfg['run_name']
        for which in args.which:
            paths = list(directory.glob('best-balanced-*.ckpt')) if which == 'best' else [directory/'last.ckpt']
            if len(paths) != 1 or not paths[0].is_file(): raise RuntimeError(f'Missing/ambiguous {which}: {directory}')
            checkpoint = paths[0]; payload, _ = native_checkpoint(checkpoint, cfg); del payload
            suffix = 'full' if not args.max_images else f'SMOKE-first{args.max_images}'
            name = f'{which}-{checkpoint.stem}-{file_digest(checkpoint)[:10]}-{args.intervention}-{suffix}'
            command = [sys.executable, '-u', '-m', 'experiments.observed_detail.evaluate',
                '--ckpt', str(checkpoint), '--data-root', str(args.data_root.resolve()),
                '--output-root', str(folder/'evaluations'), '--result-name', name,
                '--intervention', args.intervention, '--tasks', *args.tasks,
                '--denoise-sigmas', '25', '--seed', '0', '--max-images', str(args.max_images),
                '--save-images', '--resume-evaluation', '--tile-size', '256', '--tile-overlap', '32', '--tile-tasks', 'deblur']
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                ensure_gpu_idle(); subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__': main()
