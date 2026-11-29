"""Offline three-arm main encoder replacement with bounded preparation."""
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
import torch
from experiments.multiscale_tksa import run as parent
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.value_source_resume import validate_best_bookkeeping
from utils.evaluation_progress import atomic_json, protocol_digest
from .runtime import ROOT, VARIANTS, source_digest
from .data import FULL_LIMITS
from .prepare import paths, check_prepared


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=parent.DEFAULT_SOURCE)
    p.add_argument('--tag', default='star-encoder-v1')
    p.add_argument('--arms', nargs='+', choices=tuple(VARIANTS), default=['star', 'spatial', 'control'])
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--precision', choices=('bf16-mixed', '32-true'), default='bf16-mixed')
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--backbone-lr', type=float, default=2e-6)
    p.add_argument('--new-module-lr', type=float, default=5e-5)
    p.add_argument('--prepare-lr', type=float, default=1e-4)
    p.add_argument('--prepare-max-steps', type=int, default=2048)
    p.add_argument('--prepare-min-steps', type=int, default=256)
    p.add_argument('--prepare-check-every', type=int, default=128)
    p.add_argument('--prepare-patience', type=int, default=4)
    p.add_argument('--prepare-per-task', type=int, default=4)
    p.add_argument('--init-tolerance', type=float, default=.15)
    p.add_argument('--full-validation-every', type=int, default=5)
    p.add_argument('--audit-per-task', type=int, default=4)
    p.add_argument('--phase', choices=('train', 'prepare', 'audit', 'evaluate', 'report'), default='train')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda', help='audit/preparation only; formal training uses CUDA')
    p.add_argument('--which', nargs='+', choices=('best', 'last'), default=['best', 'last'])
    p.add_argument('--data-root', type=Path, default=Path('/home/ecust/project/data/test'))
    p.add_argument('--dry-run', action='store_true')
    return p


def configuration(args, arm):
    common = argparse.Namespace(**{**vars(args), 'arm':'single', 'sparse_updates':384, 'five_task_profile':'uniform_five'})
    cfg = parent.configuration(common)
    cfg.pop('sparse_updates'); cfg.pop('study_fingerprint')
    cfg.update(arm=arm, star_encoder_version=1, source_sha256=source_digest(),
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        report_directory=str(ROOT/'experiment_results/star_encoder'/args.tag/arm),
        backbone_scope='all', targets=['encoder_level1.2','encoder_level1.3','encoder_level2.4','encoder_level2.5'],
        architecture='source soft-TKSA unchanged' if arm == 'control' else 'four complete main-encoder StarBlocks; '+arm+' filters',
        preserved='three trained soft bands, original FreRefine, single decoder TKSA; no auxiliary encoder, dual fusion, expert or paired sampler',
        migration='bounded teacher-block I/O preparation on training images; reject excessive heldout initial damage; no old MDTA in selected inference blocks',
        selection='FP32 full-image training-side holdout five-task equal mean delta vs official; evaluated every full_validation_every epochs',
        crop_validation='370 fixed center crops, FP32, identical skimage PSNR/SSIM to testing; trend only',
        full_validation_limits={str(k):v for k,v in FULL_LIMITS.items()}, full_validation_every=args.full_validation_every,
        audit_per_task=args.audit_per_task, prepare_lr=args.prepare_lr, prepare_max_steps=args.prepare_max_steps,
        prepare_min_steps=args.prepare_min_steps, prepare_check_every=args.prepare_check_every,
        prepare_patience=args.prepare_patience, prepare_per_task=args.prepare_per_task, init_tolerance=args.init_tolerance,
        controls='same source/data/order/formal steps/all-scope LRs; star/spatial same heads and gates, different near-capacity filters',
        preparation_budget='extra module-fitting compute recorded separately for star/spatial; no teacher during formal L1 training')
    cfg['study_fingerprint'] = protocol_digest(cfg)
    return cfg


def command(cfg, path, resume=None):
    argv = parent.command({**cfg, 'arm':'single'}, path, resume)
    argv[3] = 'experiments.star_encoder.train'
    argv[argv.index('--model-variant')+1] = VARIANTS[cfg['arm']]
    argv[argv.index('--cart-backbone-scope')+1] = 'all'
    if resume is None:
        argv[argv.index('--init-backbone')+1] = str(paths(cfg)[1])
    return argv


def checkpoint_status(cfg, directory):
    directory = Path(directory); last = directory/'last.ckpt'; bests = list(directory.glob('best-balanced-*.ckpt'))
    if len(bests) > 1:
        raise RuntimeError('Multiple balanced best snapshots')
    candidates = ([last] if last.exists() else [])+bests
    if not candidates:
        if list(directory.glob('*.ckpt')) or (directory/'training_complete.json').exists():
            raise RuntimeError('Unsupported partial checkpoint directory')
        return None, False
    rows = []
    for path in candidates:
        cp = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        hp = cp['hyper_parameters']; epoch = cp['epoch']+1; step = epoch*384
        if hp.get('star_encoder_version') != 1 or hp.get('study_configuration') != cfg:
            raise RuntimeError('Training source/configuration changed')
        from .model import ARMS
        if (int(cp['state_dict'].get('net._star_encoder_arm',-1)) != ARMS.index(cfg['arm'])
                or int(cp['state_dict'].get('net._star_encoder_version',0)) != 1):
            raise RuntimeError('Checkpoint model arm/version differs')
        if not 1 <= epoch <= cfg['epochs'] or cp.get('global_step') != step or cp.get('context_spatial_optimizer_steps') != dict(attempted=step, successful=step):
            raise RuntimeError('Only complete finite-update epochs may resume')
        if len(cp.get('optimizer_states', [])) != 1 or len(cp.get('lr_schedulers', [])) != 1:
            raise RuntimeError('Missing optimizer/scheduler')
        opt = cp['optimizer_states'][0]
        rates = dict(frequency_shared=cfg['lr'], new_modules=cfg['new_module_lr'], main_backbone=cfg['backbone_lr'])
        if (not opt.get('state') or [g['name'] for g in opt['param_groups']] != list(rates)
                or {g['name']:g['lr'] for g in opt['param_groups']} != rates or cp['lr_schedulers'][0]['last_epoch'] != step):
            raise RuntimeError('Optimizer groups/moments/schedule changed')
        for key, count in [('epoch_loop.batch_progress',1536), ('epoch_loop.val_loop.batch_progress',370)]:
            progress = cp['loops']['fit_loop'][key]
            if not progress['is_last_batch'] or any(progress['current'][k] != count for k in ('ready','started','processed','completed')):
                raise RuntimeError('Incomplete epoch loops')
        if path in bests and epoch % cfg['full_validation_every']:
            raise RuntimeError('Best must have full-image selection metrics')
        rows.append((epoch, path == last, path, cp))
    epoch, _, path, cp = max(rows, key=lambda r:r[:2])
    if bests:
        validate_best_bookkeeping(cp, directory)
    elif epoch >= cfg['full_validation_every']:
        raise RuntimeError('Missing full-validation selected best')
    done = directory/'training_complete.json'
    if done.exists() and (epoch != cfg['epochs'] or json.loads(done.read_text()).get('completed_epochs') != epoch):
        raise RuntimeError('Completion marker disagrees with saved epoch')
    return path, epoch == cfg['epochs']


def evaluation_commands(args, cfg):
    directory = ROOT/'experiment_checkpoints'/cfg['run_name']; result = []
    for label in args.which:
        files = list(directory.glob('best-balanced-*.ckpt')) if label == 'best' else [directory/'last.ckpt']
        if len(files) != 1 or not files[0].is_file():
            raise RuntimeError(f'Expected one {label} checkpoint in {directory}')
        cp = torch.load(files[0], map_location='cpu', weights_only=False, mmap=True)
        hp = cp['hyper_parameters']
        if hp.get('star_encoder_version') != 1 or hp.get('study_configuration') != cfg:
            raise RuntimeError('Evaluation checkpoint differs from the recorded recipe')
        epoch = cp['epoch']+1
        if cp.get('global_step') != epoch*384 or cp.get('context_spatial_optimizer_steps') != dict(attempted=epoch*384,successful=epoch*384):
            raise RuntimeError('Only completely saved epochs may be evaluated')
        print(f'{cfg["arm"]} {label}: completed epoch {epoch}', flush=True)
        result.append([sys.executable,'-u','-m','experiments.star_encoder.evaluate','--ckpt',str(files[0]),
            '--data-root',str(args.data_root.resolve()),'--output-root',str(Path(cfg['report_directory']).parent/'evaluations'),
            '--result-name',f'{cfg["arm"]}-{label}-epoch{epoch:03d}-full-test',
            '--tasks','enhance','denoise','derain','dehaze','deblur','--denoise-sigmas','25','--seed','0',
            '--max-images','0','--save-images','--resume-evaluation','--tile-size','256','--tile-overlap','32',
            '--tile-tasks','deblur','--tile-batch-size','1'])
    return result


def report(output, arms):
    rows = []
    for arm in arms:
        records = [json.loads(p.read_text()) for p in (output/arm).glob('full-validation-*.json')]
        if records:
            best = max(records, key=lambda r:r['score'])
            rows.append(dict(arm=arm, epoch=best['epoch'], score=best['score'],
                             **{t:m['psnr'] for t,m in best['metrics']['current'].items()}))
    if rows:
        with (output/'validation_comparison.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)


def main():
    args = parser().parse_args()
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs < 1
            or not 1 <= args.full_validation_every <= args.epochs
            or len(set(args.arms)) != len(args.arms) or len(set(args.which)) != len(args.which)):
        raise ValueError('Invalid run identity/budget/duplicate selection')
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr,args.backbone_lr,args.new_module_lr,args.prepare_lr,args.init_tolerance)):
        raise ValueError('Invalid learning rate/tolerance')
    if not (0 <= args.prepare_min_steps <= args.prepare_max_steps and args.prepare_max_steps >= 1
            and min(args.prepare_check_every,args.prepare_patience,args.prepare_per_task,args.audit_per_task) >= 1):
        raise ValueError('Invalid preparation limits')
    output = ROOT/'experiment_results/star_encoder'/args.tag
    if args.phase == 'report':
        if not args.dry_run: report(output,args.arms)
        return
    jobs = [configuration(args,arm) for arm in args.arms]
    for cfg in jobs:
        path = Path(cfg['report_directory'])/'configuration.json'
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise RuntimeError('Signed recipe changed; use a new tag')
    def execute():
        for cfg in jobs:
            path = Path(cfg['report_directory'])/'configuration.json'
            if args.phase == 'evaluate':
                if not path.exists(): raise RuntimeError('Missing training configuration')
                for argv in evaluation_commands(args,cfg):
                    print(shlex.join(argv),flush=True)
                    if not args.dry_run: ensure_gpu_idle(); subprocess.run(argv,cwd=ROOT,check=True)
                continue
            if args.phase == 'audit':
                if not args.dry_run:
                    if args.device == 'cuda': ensure_gpu_idle()
                    from .audit import run
                    run(cfg,args.device)
                continue
            resume, complete = checkpoint_status(cfg,ROOT/'experiment_checkpoints'/cfg['run_name'])
            argv = command(cfg,path,resume)
            print('Bounded preparation then: '+shlex.join(argv),flush=True)
            if args.dry_run or complete: continue
            if args.device == 'cuda' or args.phase == 'train': ensure_gpu_idle()
            atomic_json(path,cfg)
            from .prepare import run as prepare
            prepare(cfg,args.device)
            if args.phase == 'train':
                ensure_gpu_idle(); subprocess.run(argv,cwd=ROOT,check=True); report(output,args.arms)
    if args.dry_run:
        execute(); print('Dry run only; no fitting, training, inference or output files.'); return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); execute()


if __name__ == '__main__':
    main()
