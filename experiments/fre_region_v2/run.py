"""Prepare independent recipes and print/run an offline sequential experiment queue."""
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
from .runtime import ROOT, digest, file_digest, code_digest, atomic_json, check_configuration


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', default='fre-region-v2')
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--train-root', type=Path, default=ROOT/'data_reduced/Train')
    init = p.add_mutually_exclusive_group()
    init.add_argument('--init-backbone', type=Path)
    init.add_argument('--from-scratch', action='store_true')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--samples-per-epoch', type=int, default=3072)
    p.add_argument('--patch-size', type=int, default=128)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--accumulate', type=int, default=4)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--validation-fraction', type=float, default=.1)
    p.add_argument('--seed', type=int, default=20261013)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--precision', choices=('bf16-mixed', '32-true'), default='bf16-mixed')
    p.add_argument('--lr', type=float, help='Default: transfer 2e-5; scratch 2e-4')
    p.add_argument('--backbone-lr', type=float)
    p.add_argument('--new-module-lr', type=float)
    p.add_argument('--schedule', choices=('constant', 'cosine'), default='constant')
    p.add_argument('--min-lr', type=float, default=1e-6)
    p.add_argument('--warmup-epochs', type=int, default=0)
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
    if not re.fullmatch('[A-Za-z0-9_-]+', args.tag): raise ValueError('Unsafe tag')
    if len(set(args.arms)) != len(args.arms): raise ValueError('Repeated experimental arm')
    if min(args.epochs, args.samples_per_epoch, args.batch_size, args.accumulate) < 1:
        raise ValueError('Positive training budgets required')
    if args.samples_per_epoch % (args.batch_size*args.accumulate):
        raise ValueError('samples-per-epoch must be divisible by effective batch for matched complete updates')
    if args.patch_size < 16 or args.patch_size % 8 or args.window < 2:
        raise ValueError('Patch >=16 divisible by8 and window>=2 required')
    if not 0 < args.validation_fraction < .5 or not 0 <= args.warmup_epochs <= args.epochs:
        raise ValueError('Use a nonempty TRAIN holdout, and a valid warmup')
    if args.num_workers < 0 or args.audit_per_task < 0: raise ValueError('Negative workers/audit count')
    if args.until_epoch is not None and not 1 <= args.until_epoch <= args.epochs:
        raise ValueError('Execution boundary outside total training horizon')
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0 or not math.isfinite(args.clip_grad) or args.clip_grad < 0:
        raise ValueError('Invalid decay/gradient clipping')
    source = None if args.from_scratch else (args.init_backbone or ROOT/'ckpt/adair5d.ckpt').resolve(strict=True)
    frequency_lr = args.lr if args.lr is not None else (2e-4 if args.from_scratch else 2e-5)
    backbone_lr = args.backbone_lr if args.backbone_lr is not None else (frequency_lr if args.from_scratch else 2e-6)
    new_lr = args.new_module_lr if args.new_module_lr is not None else (frequency_lr if args.from_scratch else 5e-5)
    if any(not math.isfinite(v) or v <= 0 for v in (frequency_lr, backbone_lr, new_lr, args.min_lr)):
        raise ValueError('Positive finite learning rates required')
    if args.schedule == 'cosine' and args.min_lr > min(frequency_lr, backbone_lr, new_lr):
        raise ValueError('Cosine floor must not exceed any group peak')
    records, summary = inventory(args.train_root, (25,))
    train, val = split_records(records, args.validation_fraction, args.seed)
    tasks = {'denoise_25', 'derain', 'dehaze', 'deblur', 'enhance'}
    if {r['task'] for r in train} != tasks or {r['task'] for r in val} != tasks:
        raise RuntimeError('All five tasks must exist in both disjoint splits')
    manifest = dict(train=train, validation=val)
    base = ROOT/'experiment_results/fre_region_v2'/args.tag
    shared = dict(version=VERSION, tag=args.tag, seed=args.seed, code_sha256=code_digest(),
        train_root=str(args.train_root.resolve()), inventory=summary, manifest=str(base/'manifest.json'),
        split_sha256=digest(manifest), train_counts=dict(Counter(r['task'] for r in train)),
        validation_counts=dict(Counter(r['task'] for r in val)), validation_fraction=args.validation_fraction,
        init_backbone=str(source) if source else None, init_sha256=file_digest(source) if source else None,
        epochs=args.epochs, samples_per_epoch=args.samples_per_epoch, patch_size=args.patch_size,
        batch_size=args.batch_size, accumulate=args.accumulate, num_workers=args.num_workers,
        window=args.window, precision=args.precision, activation_checkpoint=args.activation_checkpoint,
        lr=frequency_lr, frequency_lr=frequency_lr, backbone_lr=backbone_lr, new_module_lr=new_lr,
        schedule=args.schedule, min_lr=args.min_lr, warmup_epochs=args.warmup_epochs,
        weight_decay=args.weight_decay, clip_grad=args.clip_grad, audit_per_task=args.audit_per_task,
        fft_weight=0., fft_reference_size=128, loss='RGB L1 only; no auxiliary/task/frequency loss',
        sampling='Uniform FIVE tasks, sigma25 ONLY; fixed draws WITH replacement; no per-epoch coverage guarantee',
        validation='Fixed center crops from scene-grouped TRAIN holdout; NOT test metrics',
        selection='Equal-five-task mean validation crop PSNR; no regression veto/early stopping',
        initialization='SCRATCH' if args.from_scratch else 'Exact original AdaIR transfer; no teacher fitting; epoch-zero regression explicitly reported',
        architecture='Original backbone; all-scale soft bands + AFEM; ALL FreRefine and terminal Q/K/V/output weights retained; A/B/C change relation scope/condition only')
    jobs = []
    for arm in args.arms:
        cfg = dict(shared, arm=arm, model_variant='fre_region_v2_'+arm)
        cfg['fingerprint'] = digest(cfg)
        path = base/arm/'configuration.json'
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise RuntimeError(f'Recipe already exists with different settings: {path}; use a new --tag')
        command = [sys.executable, '-u', '-m', 'experiments.fre_region_v2.train', '--study-config', str(path), '--device', args.device]
        # Queue resume must also allow B/C that have never started yet.
        last = ROOT/'experiment_checkpoints'/f'{cfg["tag"]}-{arm}'/'last.ckpt'
        if args.resume and last.exists(): command.append('--resume')
        if args.until_epoch is not None: command += ['--until-epoch', str(args.until_epoch)]
        jobs.append((cfg, path, command))
    old_manifest = base/'manifest.json'
    if old_manifest.exists() and json.loads(old_manifest.read_text()) != manifest:
        raise RuntimeError('Existing train/validation manifest differs')
    return base, manifest, jobs


def main():
    args = parser().parse_args(); base, manifest, jobs = prepare(args)
    for cfg, path, command in jobs:
        print(json.dumps(dict(arm=cfg['arm'], initialization=cfg['initialization'],
            train_root=cfg['train_root'], train_counts=cfg['train_counts'], validation_counts=cfg['validation_counts'],
            epochs=cfg['epochs'], batches_per_epoch=math.ceil(cfg['samples_per_epoch']/cfg['batch_size']),
            updates_per_epoch=cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate']),
            group_peak_lrs=dict(backbone=cfg['backbone_lr'], frequency=cfg['frequency_lr'], new=cfg['new_module_lr']),
            schedule=cfg['schedule'], sampling=cfg['sampling'], configuration=str(path)), ensure_ascii=False), flush=True)
        print(shlex.join(command), flush=True)
    if args.dry_run:
        print('Dry run: READ ONLY. No files written, model forward, GPU allocation, fitting or training.', flush=True)
        return
    # Do not interrupt existing user work. The explicit offline command, not
    # imports or dry-run, is the only path that launches training.
    from experiments.official_msfn.run import ensure_gpu_idle
    base.mkdir(parents=True, exist_ok=True)
    with (base/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cfg, path, command in jobs:
            ensure_gpu_idle()
            atomic_json(base/'manifest.json', manifest); atomic_json(path, cfg)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__': main()
