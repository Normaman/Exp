"""Prepare and run ONLY a raised-LR native continuation; never starts on dry-run."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys

import torch
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json
from .runtime import (ROOT, DEFAULT_SOURCE, inspect_parent, configuration, validate_configuration,
                      transition_payload, native_checkpoint, rates)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', default='bottleneck-afem-high-lr-v1')
    p.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    p.add_argument('--additional-epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--backbone-lr', type=float, default=5e-6)
    p.add_argument('--new-module-lr', type=float, default=5e-5)
    p.add_argument('--phase', choices=('prepare', 'train', 'evaluate', 'report'), default='train')
    p.add_argument('--which', nargs='+', choices=('best', 'last'), default=['best', 'last'])
    p.add_argument('--data-root', type=Path, default=Path('/home/ecust/project/data/test'))
    p.add_argument('--dry-run', action='store_true')
    return p


def status(cfg):
    folder = ROOT/'experiment_checkpoints'/cfg['run_name']
    best = list(folder.glob('best-balanced-*.ckpt'))
    if len(best) > 1:
        raise RuntimeError('Multiple continuation validation-best files')
    paths = ([folder/'last.ckpt'] if (folder/'last.ckpt').exists() else [])+best
    if not paths:
        return None, False
    rows = []
    for path in paths:
        _, epoch = native_checkpoint(path, cfg)
        rows.append((epoch, path.name == 'last.ckpt', path))
    epoch, _, path = max(rows)
    return path, epoch == cfg['epochs']


def prepare(cfg, saved):
    root = Path(cfg['report_directory']); root.mkdir(parents=True, exist_ok=True)
    folder = ROOT/'experiment_checkpoints'/cfg['run_name']; folder.mkdir(parents=True, exist_ok=True)
    transition = folder/'transition.ckpt'
    if transition.exists():
        _, epoch = native_checkpoint(transition, cfg)
        if epoch != cfg['continuation_start_epoch']:
            raise RuntimeError('Transition epoch changed')
    else:
        value = transition_payload(saved, cfg)
        tmp = transition.with_suffix('.ckpt.tmp')
        torch.save(value, tmp); tmp.replace(transition)
    parent_root = Path(cfg['parent_configuration']['report_directory'])
    reference = parent_root.parent/'full-validation-reference.json'
    target = root.parent/'full-validation-reference.json'
    if reference.exists() and not target.exists():
        # The shared full-validation function independently revalidates the
        # cache against source/official/data/inventory before using it.
        atomic_json(target, json.loads(reference.read_text()))
    atomic_json(root/'initialization.json', dict(study_fingerprint=cfg['study_fingerprint'],
        parent_checkpoint=cfg['parent_checkpoint'], parent_checkpoint_sha256=cfg['parent_checkpoint_sha256'],
        start_epoch=cfg['continuation_start_epoch'], target_epoch=cfg['epochs'],
        previous_learning_rates=cfg['parent_learning_rates'], new_learning_rates=rates(cfg),
        native_optimizer_moments_preserved=True, loop_counters_preserved=True,
        sampler_epoch_preserved=True, model_weights_unchanged=True, fitting_executed=False,
        original_best_preserved=cfg['parent_best_checkpoint'],
        note='New phase best is selected separately; original best is never copied over/deleted'))
    return transition


def training_command(config_path, checkpoint):
    return [sys.executable, '-u', '-m', 'experiments.bottleneck_afem_continue.train',
            '--study-config', str(config_path), '--resume', str(checkpoint)]


def evaluation_commands(args, cfg):
    directory = ROOT/'experiment_checkpoints'/cfg['run_name']
    commands = []
    for which in args.which:
        paths = list(directory.glob('best-balanced-*.ckpt')) if which == 'best' else [directory/'last.ckpt']
        if len(paths) != 1 or not paths[0].is_file():
            raise RuntimeError(f'Expected one {which} in {directory}; a new best first appears after five extra epochs')
        _, epoch = native_checkpoint(paths[0], cfg)
        commands.append([sys.executable, '-u', '-m', 'experiments.bottleneck_afem_continue.evaluate',
            '--ckpt', str(paths[0]), '--data-root', str(args.data_root.resolve()),
            '--output-root', str(Path(cfg['report_directory']).parent/'evaluations'),
            '--result-name', f'rfem_afem-{which}-cum{epoch:03d}-plus{epoch-cfg["continuation_start_epoch"]:03d}-full-test',
            '--tasks', 'enhance', 'denoise', 'derain', 'dehaze', 'deblur', '--denoise-sigmas', '25',
            '--seed', '0', '--max-images', '0', '--save-images', '--resume-evaluation',
            '--tile-size', '256', '--tile-overlap', '32', '--tile-tasks', 'deblur', '--tile-batch-size', '1'])
    return commands


def report(cfg):
    root = Path(cfg['report_directory'])
    for path in sorted(root.glob('full-validation-*.json')):
        value = json.loads(path.read_text())
        print(json.dumps(dict(epoch=value['epoch'], additional_epoch=value['continuation_epoch'],
                              score=value['score'], delta_vs_source=value['delta_vs_source'],
                              delta_vs_start=value.get('delta_vs_continuation_start')), ensure_ascii=False), flush=True)
    if (root/'reports.log').exists():
        print((root/'reports.log').read_text(), flush=True)


def main():
    args = parser().parse_args()
    if (not re.fullmatch('[A-Za-z0-9_-]+', args.tag) or args.additional_epochs < 1
            or len(set(args.which)) != len(args.which)):
        raise ValueError('Invalid tag/budget/duplicate checkpoint selection')
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.backbone_lr, args.new_module_lr)):
        raise ValueError('Positive finite learning rates required')
    path = ROOT/'experiment_results/bottleneck_afem_continue'/args.tag/'rfem_afem/configuration.json'
    inspection = None
    if args.phase in ('report', 'evaluate'):
        cfg = json.loads(path.read_text()); validate_configuration(cfg)
    else:
        inspection = inspect_parent(args.source)
        cfg = configuration(args, inspection)
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise RuntimeError('Continuation recipe changed; use a new tag')
    checkpoint, complete = status(cfg)
    proposed = checkpoint or ROOT/'experiment_checkpoints'/cfg['run_name']/'transition.ckpt'
    commands = (evaluation_commands(args, cfg) if args.phase == 'evaluate' else
                [training_command(path, proposed)] if args.phase == 'train' and not complete else [])
    print(json.dumps(dict(parent_epoch=cfg['continuation_start_epoch'],
        target_epoch=cfg['epochs'], additional_epochs=cfg['additional_epochs'],
        additional_optimizer_updates=cfg['additional_epochs']*384,
        previous_rates=cfg['parent_learning_rates'], new_rates=rates(cfg),
        all_active_backbone_unfrozen=True, same_reduced_data=True, fitting=False,
        native_moments_preserved=True, complete=complete, run_name=cfg['run_name']), indent=2), flush=True)
    for command in commands:
        print(shlex.join(command), flush=True)
    if args.dry_run:
        print('Dry run: read-only checks; NO files, inference, fitting or training.', flush=True); return
    if args.phase == 'report':
        report(cfg); return
    root = path.parent.parent; root.mkdir(parents=True, exist_ok=True)
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase in ('train', 'prepare'):
            atomic_json(path, cfg)
            transition = prepare(cfg, inspection[1])
            del inspection
            if args.phase == 'train' and not complete:
                commands = [training_command(path, checkpoint or transition)]
        for command in commands:
            ensure_gpu_idle(); subprocess.run(command, cwd=ROOT, check=True)
        if args.phase == 'train':
            report(cfg)


if __name__ == '__main__':
    main()
