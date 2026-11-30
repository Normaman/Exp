"""Prepare a matched soft/signed/local-synthesis experiment queue."""
import argparse
from collections import Counter
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys

from experiments.conditional_aflb.data import inventory, split_records
from .model import ARMS, VERSION
from .runtime import ROOT, atomic_json, code_digest, digest, file_digest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', default='fre-synthesis-v1')
    p.add_argument('--arms', nargs='+', choices=ARMS, default=['synthesis'])
    p.add_argument('--train-root', type=Path, default=ROOT / 'data_reduced/Train')
    p.add_argument('--init-backbone', type=Path, default=ROOT / 'ckpt/adair5d.ckpt')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--samples-per-epoch', type=int, default=3072)
    p.add_argument('--patch-size', type=int, default=128)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--accumulate', type=int, default=4)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--validation-fraction', type=float, default=.1)
    p.add_argument('--seed', type=int, default=20261013)
    p.add_argument('--precision', choices=('bf16-mixed', '32-true'), default='bf16-mixed')
    p.add_argument('--backbone-lr', type=float, default=2e-6)
    p.add_argument('--frequency-lr', type=float, default=2e-5)
    p.add_argument('--new-module-lr', type=float, default=5e-5)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--clip-grad', type=float, default=1.)
    p.add_argument('--audit-per-task', type=int, default=1)
    p.add_argument('--activation-checkpoint', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--until-epoch', type=int)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dry-run', action='store_true')
    return p


def prepare(args):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.tag):
        raise ValueError('Tag may contain only letters, digits, underscores and hyphens')
    if not args.arms or len(set(args.arms)) != len(args.arms):
        raise ValueError('Choose one or more distinct arms')
    if min(args.epochs, args.samples_per_epoch, args.batch_size, args.accumulate) < 1:
        raise ValueError('Epoch, sample and batch counts must be positive')
    if args.samples_per_epoch % (args.batch_size * args.accumulate):
        raise ValueError('Samples per epoch must divide evenly into complete optimizer updates')
    if args.patch_size < 16 or args.patch_size % 8 or not 0 < args.validation_fraction < .5:
        raise ValueError('Patch size must be >=16 and divisible by8; validation fraction must be in (0,.5)')
    if args.num_workers < 0 or args.audit_per_task < 0 or args.weight_decay < 0 or args.clip_grad < 0:
        raise ValueError('Invalid negative worker/audit/optimizer option')
    if args.until_epoch is not None and not 1 <= args.until_epoch <= args.epochs:
        raise ValueError('Execution boundary must be within the configured training horizon')
    for value in (args.backbone_lr, args.frequency_lr, args.new_module_lr):
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Learning rates must be positive and finite')
    source = args.init_backbone.resolve(strict=True)
    records, inventory_summary = inventory(args.train_root, (25,))
    train, validation = split_records(records, args.validation_fraction, args.seed)
    required = {'denoise_25', 'derain', 'dehaze', 'deblur', 'enhance'}
    if {row['task'] for row in train} != required or {row['task'] for row in validation} != required:
        raise RuntimeError('All five tasks must be present in both disjoint train and validation splits')
    manifest = dict(train=train, validation=validation)
    base = ROOT / 'experiment_results/fre_synthesis' / args.tag
    common = dict(
        version=VERSION, tag=args.tag, seed=args.seed, code_sha256=code_digest(),
        train_root=str(args.train_root.resolve()), inventory=inventory_summary,
        manifest=str(base / 'manifest.json'), split_sha256=digest(manifest),
        train_counts=dict(Counter(r['task'] for r in train)),
        validation_counts=dict(Counter(r['task'] for r in validation)),
        validation_fraction=args.validation_fraction,
        init_backbone=str(source), init_sha256=file_digest(source),
        epochs=args.epochs, samples_per_epoch=args.samples_per_epoch, patch_size=args.patch_size,
        batch_size=args.batch_size, accumulate=args.accumulate, num_workers=args.num_workers,
        precision=args.precision, activation_checkpoint=args.activation_checkpoint,
        lr=args.backbone_lr, backbone_lr=args.backbone_lr, frequency_lr=args.frequency_lr,
        new_module_lr=args.new_module_lr, weight_decay=args.weight_decay, clip_grad=args.clip_grad,
        audit_per_task=args.audit_per_task, fft_weight=0., fft_reference_size=128,
        schedule='constant', warmup_epochs=0, min_lr=1e-6,
        loss='RGB L1 only; same for every arm',
        sampling='Five restoration tasks sampled equally; denoise sigma25 only; replacement draws, no per-epoch coverage guarantee',
        validation='Fixed center crops from a scene-grouped TRAIN holdout; not test metrics',
        selection='Equal five-task mean validation crop PSNR; no automatic stopping or LR change',
        initialization='Official AdaIR weights; common soft-band + bottleneck-AFEM carrier; no teacher fitting',
        architecture=('soft: magnitude IFFT control; signed: real low + residual high; synthesis: signed plus '
                      'zero-initialized local band correction, repeated at Fre1/Fre2/Fre3'))
    jobs = []
    for arm in args.arms:
        cfg = dict(common, arm=arm, model_variant='fre_synthesis_' + arm)
        cfg['fingerprint'] = digest(cfg)
        config_path = base / arm / 'configuration.json'
        if config_path.exists() and json.loads(config_path.read_text()) != cfg:
            raise RuntimeError(f'Existing recipe differs: {config_path}; select a fresh --tag')
        command = [sys.executable, '-u', '-m', 'experiments.fre_synthesis.train',
                   '--study-config', str(config_path), '--device', args.device]
        last = ROOT / 'experiment_checkpoints' / f'{args.tag}-{arm}' / 'last.ckpt'
        if args.resume and last.exists():
            command.append('--resume')
        if args.until_epoch is not None:
            command += ['--until-epoch', str(args.until_epoch)]
        jobs.append((cfg, config_path, command))
    old_manifest = base / 'manifest.json'
    if old_manifest.exists() and json.loads(old_manifest.read_text()) != manifest:
        raise RuntimeError('Existing train/validation split differs from current inventory')
    return base, manifest, jobs


def main():
    args = parser().parse_args()
    base, manifest, jobs = prepare(args)
    for cfg, path, command in jobs:
        print(json.dumps(dict(arm=cfg['arm'], train_root=cfg['train_root'],
            train_counts=cfg['train_counts'], validation_counts=cfg['validation_counts'],
            epochs=cfg['epochs'], microbatches_per_epoch=cfg['samples_per_epoch']//cfg['batch_size'],
            optimizer_updates_per_epoch=cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate']),
            learning_rates=dict(backbone=cfg['backbone_lr'], frequency=cfg['frequency_lr'],
                                new_module=cfg['new_module_lr']),
            initialization=cfg['initialization'], configuration=str(path)), ensure_ascii=False), flush=True)
        print(shlex.join(command), flush=True)
    if args.dry_run:
        print('Dry run: no files written and no model/GPU/training process started.', flush=True)
        return
    from experiments.official_msfn.run import ensure_gpu_idle
    base.mkdir(parents=True, exist_ok=True)
    with (base / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cfg, path, command in jobs:
            ensure_gpu_idle()
            atomic_json(base / 'manifest.json', manifest)
            atomic_json(path, cfg)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
