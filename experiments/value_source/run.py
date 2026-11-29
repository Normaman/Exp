"""Offline, matched-budget value-source ablation; no automatic LR decay."""
import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys

from experiments.structure_matching.run import checkpoint_status, train_command as parent_command
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .model import ARMS
from .runtime import ROOT, VARIANTS, source_digest, training_data_digest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', default='value-source-v1')
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--phase', choices=('train', 'evaluate', 'all', 'report'), default='train')
    p.add_argument('--precision', choices=('bf16-mixed', '32-true'), default='bf16-mixed')
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--backbone-lr', type=float, default=2e-6)
    p.add_argument('--new-module-lr', type=float, default=5e-5)
    p.add_argument('--mix-strength', type=float, default=.25)
    p.add_argument('--mix-updates', type=int, default=384)
    p.add_argument('--audit-per-task', type=int, default=8)
    p.add_argument('--official', type=Path, default=ROOT/'ckpt/adair5d.ckpt')
    p.add_argument('--data-root', type=Path, default=Path('/home/ecust/project/data/test'))
    p.add_argument('--tasks', nargs='+', choices=('enhance', 'denoise', 'derain', 'dehaze', 'deblur'),
                   default=['enhance', 'denoise', 'derain', 'dehaze', 'deblur'])
    p.add_argument('--gopro-samples', type=int, choices=(0, 100), default=0,
                   help='0: full GoPro; 100: reproducible random subset, seed20261020')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--preflight-only', action='store_true',
                   help='Check synthetic GPU forward/backward and disposable Adam update; no formal training')
    return p


def configuration(args, arm, code, data, official):
    cfg = dict(version=1, arm=arm, epochs=args.epochs,
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        official=str(args.official.resolve()), official_sha256=official,
        source_sha256=code, training_data_sha256=data, precision=args.precision,
        lr=args.lr, backbone_lr=args.backbone_lr, new_module_lr=args.new_module_lr,
        mix_strength=args.mix_strength, mix_updates=args.mix_updates,
        audit_per_task=args.audit_per_task,
        report_directory=str(ROOT/'experiment_results/value_source'/args.tag/arm),
        recipe='original_profile; 3072 samples; crop192; batch2/accumulate4; seed20261013; val0.1',
        schedule='constant peaks; no LR warmup or decay; local strength alone ramps over mix_updates',
        backbone='decoder_latent + original frequency modules; encoder frozen',
        loss='final_L1_only', target='decoder_level1.2.attn',
        mechanism='native + beta * P(aggregate(source)-source); conv uses beta * P(local(pre_V))',
        matching='same x/tone/post-channel compatibility in pre and post; no clean input',
        source='pre: qkv V before channel attention; post: output of channel attention; conv: pre V',
        value_units='detached per-image source RMS matched to native channel RMS in all arms',
        migration='start exactly at official output; common P identity; fixed beta schedule; no learnable gamma',
        selection='five family mean delta PSNR; denoise sigmas averaged first; no gates or regression penalty',
        controls='pre/post identical parameters; conv uses nearest-width ordinary bottleneck, no dummy weights',
        test_policy='24/74 diagnostic only; test metrics never select training weights')
    cfg['study_fingerprint'] = protocol_digest(cfg)
    return cfg


def train_command(cfg, path, resume=None):
    command = parent_command({**cfg, 'arm': 'conv'}, path, resume)
    command[3] = 'experiments.value_source.train'
    command[command.index('--model-variant')+1] = VARIANTS[cfg['arm']]
    return command


def best_checkpoint(cfg):
    directory = ROOT/'experiment_checkpoints'/cfg['run_name']
    files = list(directory.glob('best-balanced-*.ckpt'))
    if len(files) != 1:
        raise RuntimeError(f'Expected one validation-selected best for {cfg["arm"]}: {directory}. '
                           'Train that arm first, or pass the tag/epochs used for its training.')
    return files[0]


def evaluation_commands(args, cfg, output):
    best = best_checkpoint(cfg)
    standard = [task for task in ('enhance', 'denoise', 'derain', 'dehaze') if task in args.tasks]
    standard_name = 'standard-full' if len(standard) == 4 else 'standard-'+'-'.join(standard)
    scopes = [(standard, args.data_root.resolve(), cfg['arm']+'-'+standard_name)] if standard else []
    if 'deblur' in args.tasks:
        if args.gopro_samples:
            # Existing sampling helper only creates symlinks and a fixed manifest.
            from experiments.frequency_validation_suite.evaluate_selected import prepare_gopro_data
            subset = output/'gopro-random100-seed20261020'
            sample_args = argparse.Namespace(data_root=args.data_root.resolve(), output=subset,
                                             gopro_samples=100, sample_seed=20261020)
            root = subset/'sample_data' if args.dry_run else prepare_gopro_data(sample_args)
            scopes.append((['deblur'], root, cfg['arm']+'-gopro-random100-seed20261020'))
        else:
            scopes.append((['deblur'], args.data_root.resolve(), cfg['arm']+'-gopro-full'))
    return [[sys.executable, '-u', '-m', 'experiments.value_source.evaluate',
        '--ckpt', str(best), '--data-root', str(root), '--output-root', str(output/'evaluations'),
        '--result-name', name, '--tasks', *tasks, '--seed', '0', '--max-images', '0',
        '--save-images', '--resume-evaluation', '--tile-size', '256', '--tile-overlap', '32',
        '--tile-tasks', 'deblur', '--tile-batch-size', '1'] for tasks, root, name in scopes]


def write_report(output, arms):
    from evaluate_experiment import write_csv
    validation, tests = [], []
    for arm in arms:
        history = [json.loads(path.read_text()) for path in (output/arm).glob('validation-*.json')]
        if history:
            record = max(history, key=lambda row: row['score'])
            validation.append(dict(arm=arm, best_epoch=record['epoch'], score=record['score'],
                **{key: record['deltas'][key] for key in ('denoise', 'derain', 'dehaze', 'deblur', 'enhance')}))
        for path in (output/'evaluations'/VARIANTS[arm]).glob('*/summary_metrics.csv'):
            with path.open(newline='') as handle:
                for row in csv.DictReader(handle):
                    if row['dataset'] != 'macro_average':
                        tests.append(dict(arm=arm, scope=path.parent.name, **row))
    if validation:
        write_csv(output/'validation_comparison.csv', validation, list(validation[0]))
    if tests:
        write_csv(output/'test_comparison.csv', tests, list(tests[0]))
    print(json.dumps(dict(validation=validation, test=tests), indent=2), flush=True)


def main():
    args = parser().parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.tag) or args.epochs < 1:
        raise ValueError('Invalid tag/epochs')
    if len(set(args.arms)) != len(args.arms) or len(set(args.tasks)) != len(args.tasks):
        raise ValueError('Duplicate arms/tasks')
    for value in (args.lr, args.backbone_lr, args.new_module_lr):
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Learning rates must be finite and positive')
    if not 0 < args.mix_strength <= 1 or not 1 <= args.mix_updates <= 384 or args.audit_per_task < 1:
        raise ValueError('Invalid migration strength/updates/audit count')
    output = ROOT/'experiment_results/value_source'/args.tag
    if args.phase == 'report':
        if args.preflight_only:
            raise ValueError('--preflight-only requires --phase train or all')
        if args.dry_run:
            print('Dry run: would summarize validation and test CSVs; no writes.')
        else:
            write_report(output, args.arms)
        return
    # Fail on missing evaluation weights before scanning datasets or creating output.
    if args.phase == 'evaluate':
        for arm in args.arms:
            best_checkpoint(dict(arm=arm, run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013'))
    code, data, official = source_digest(), training_data_digest(), file_digest(args.official)
    jobs = [configuration(args, arm, code, data, official) for arm in args.arms]

    def execute():
        for cfg in jobs:
            path = Path(cfg['report_directory'])/'configuration.json'
            if path.exists() and json.loads(path.read_text()) != cfg:
                raise RuntimeError(f'Configuration changed: {path}; use a new tag for a different recipe')
            directory = ROOT/'experiment_checkpoints'/cfg['run_name']
            if args.phase in ('train', 'all'):
                resume, complete = checkpoint_status(cfg, directory)
                command = train_command(cfg, path, resume)
                print(shlex.join(command), flush=True)
                if not args.dry_run and not complete:
                    logs = ROOT/'experiment_logs'/cfg['run_name']
                    if not resume and logs.exists() and not path.exists():
                        raise RuntimeError(f'Logs exist without a configuration/checkpoint: {logs}')
                    if not resume and logs.exists():
                        print('No completed epoch checkpoint; retrying from official initialization.', flush=True)
                    atomic_json(path, cfg)
                    ensure_gpu_idle()
                    subprocess.run(command, cwd=ROOT, check=True)
            if args.phase in ('evaluate', 'all'):
                if args.dry_run and args.phase == 'all' and not list(directory.glob('best-balanced-*.ckpt')):
                    print(f'EVAL after training: {directory}/best-balanced-<epoch>-<score>.ckpt; '
                          'save PNGs, FP32; full standard sets; '
                          f'GoPro={"random100" if args.gopro_samples else "full"}', flush=True)
                else:
                    for command in evaluation_commands(args, cfg, output):
                        print(shlex.join(command), flush=True)
                        if not args.dry_run:
                            ensure_gpu_idle()
                            subprocess.run(command, cwd=ROOT, check=True)
            if not args.dry_run:
                write_report(output, args.arms)
    if args.dry_run:
        if args.preflight_only:
            print('Would run synthetic GPU checks only for: ' + ', '.join(args.arms))
        else:
            execute()
        print('Dry run only; no training, inference, files or symlinks created.')
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase in ('train', 'all'):
            from .preflight import protocol, run as preflight
            proof_path = output/'preflight.json'
            proof = json.loads(proof_path.read_text()) if proof_path.exists() else {}
            if (not proof.get('passed') or proof.get('protocol') != protocol(jobs[0])
                    or not set(args.arms).issubset({row['arm'] for row in proof.get('records', [])})):
                ensure_gpu_idle()
                preflight(jobs, proof_path)
            if args.preflight_only:
                print('Preflight complete; no formal training or trained weights saved.')
                return
        elif args.preflight_only:
            raise ValueError('--preflight-only requires --phase train or all')
        execute()


if __name__ == '__main__':
    main()
