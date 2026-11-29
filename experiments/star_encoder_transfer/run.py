"""Offline 2x2 study: replacement scope x local/joint functional fitting."""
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
from experiments.star_encoder import run as base
from experiments.star_encoder.runtime import source_digest as old_digest
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.value_source_resume import validate_best_bookkeeping
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .runtime import ROOT,VARIANTS,source_digest
from .prepare import paths
from .model import ARMS


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=base.parent.DEFAULT_SOURCE)
    p.add_argument('--warm-checkpoint',type=Path,default=ROOT/'experiment_results/star_encoder/star-encoder-v1/star/preparation/fit-last.pt')
    p.add_argument('--tag',default='star-transfer-v2')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['l2_joint','all_joint','l2_local','all_local'])
    p.add_argument('--phase',choices=('prepare','train','audit','evaluate','report'),default='prepare')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--prepare-precision',choices=('bf16-mixed','32-true'),default='32-true')
    p.add_argument('--lr',type=float,default=5e-6)
    p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--prepare-lr',type=float,default=1e-4)
    p.add_argument('--prepare-max-steps',type=int,default=2048)
    p.add_argument('--prepare-check-every',type=int,default=128)
    p.add_argument('--prepare-per-task',type=int,default=4)
    p.add_argument('--init-tolerance',type=float,default=.15)
    p.add_argument('--full-validation-every',type=int,default=5)
    p.add_argument('--audit-per-task',type=int,default=4)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda',help='Fitting/audit only; formal training uses CUDA')
    p.add_argument('--which',nargs='+',choices=('best','last'),default=['best','last'])
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--dry-run',action='store_true')
    return p


def inspect_warm(path, source):
    path = path.resolve(); old_cfg = json.loads((path.parent.parent/'configuration.json').read_text())
    saved = torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    if (old_cfg.get('arm') != 'star' or old_cfg.get('source_sha256') != old_digest()
            or old_cfg.get('study_fingerprint') != saved.get('study_fingerprint')
            or old_cfg.get('source_checkpoint_sha256') != file_digest(source)
            or old_cfg.get('training_data_sha256') != base.parent.training_data_digest()):
        raise RuntimeError('Warm fitting source/data/recipe differs from the original signed study')
    best_step = 0
    for p in sorted(path.parent.glob('fit-*.json')):
        record = json.loads(p.read_text())
        if record['step'] <= saved['step'] and abs(record['worst_task_delta']-saved['best']['worst_task_delta']) < 1e-8:
            best_step = record['step']; break
    return dict(warm_checkpoint=str(path),warm_checkpoint_sha256=file_digest(path),
                warm_study_fingerprint=saved['study_fingerprint'],warm_original_source_sha256=old_cfg['source_sha256'],
                warm_best_step=best_step,prepare_draw_offset=saved['step'])


def configuration(args, arm, warm=None):
    warm = inspect_warm(args.warm_checkpoint,args.source) if warm is None else warm
    compatibility = argparse.Namespace(**{**vars(args),'prepare_min_steps':0,'prepare_patience':0})
    cfg = base.configuration(compatibility,'star')
    cfg.pop('study_fingerprint'); cfg.pop('prepare_min_steps'); cfg.pop('prepare_patience')
    scope,method = arm.split('_')
    cfg.update(**warm,arm=arm,star_transfer_version=1,source_sha256=source_digest(),
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        report_directory=str(ROOT/'experiment_results/star_encoder_transfer'/args.tag/arm),
        targets=['encoder_level2.4','encoder_level2.5'] if scope == 'l2' else cfg['targets'],
        fitting_method=method,replacement_scope=scope,prepare_precision=args.prepare_precision,
        architecture='original L1; two L2 StarBlocks' if scope == 'l2' else 'four L1/L2 StarBlocks',
        migration='warm best replacement weights + untouched soft-TKSA elsewhere; fixed additional fitting budget; no old checkpoint edits',
        preparation_budget='same fixed extra updates per arm, fresh Adam; no automatic fitting patience or early pass stop',
        fitting_objective='same per-example teacher residual-normalized feature MSE at selected blocks; no GT/output reconstruction term',
        fitting_inputs='teacher inputs to isolated blocks' if method == 'local' else 'actual differentiable student encoder chain',
        controls='2x2 scope x fitting-input comparison; same warm weights/data/order/LR/extra budget; no restoration training until explicitly requested')
    cfg['study_fingerprint'] = protocol_digest(cfg)
    return cfg


def command(cfg, path, resume=None):
    argv = base.parent.command({**cfg,'arm':'single'},path,resume)
    argv[3] = 'experiments.star_encoder_transfer.train'
    argv[argv.index('--model-variant')+1] = VARIANTS[cfg['arm']]
    argv[argv.index('--cart-backbone-scope')+1] = 'all'
    if resume is None: argv[argv.index('--init-backbone')+1] = str(paths(cfg)[1])
    return argv


def checkpoint_status(cfg, directory):
    directory = Path(directory); last = directory/'last.ckpt'; bests = list(directory.glob('best-balanced-*.ckpt'))
    if len(bests) > 1: raise RuntimeError('Multiple balanced best snapshots')
    candidates = ([last] if last.is_file() else [])+bests
    if not candidates:
        if list(directory.glob('*.ckpt')) or (directory/'training_complete.json').exists():
            raise RuntimeError('Unsupported partial transfer checkpoint directory')
        return None,False
    rows = []
    for path in candidates:
        cp = torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        hp = cp['hyper_parameters']; epoch = cp['epoch']+1; step = epoch*384
        if hp.get('star_transfer_version') != 1 or hp.get('study_configuration') != cfg:
            raise RuntimeError('Transfer configuration/version changed')
        if (int(cp['state_dict'].get('net._star_transfer_arm',-1)) != ARMS.index(cfg['arm'])
                or int(cp['state_dict'].get('net._star_transfer_version',0)) != 1):
            raise RuntimeError('Transfer model state differs')
        if not 1 <= epoch <= cfg['epochs'] or cp.get('global_step') != step or cp.get('context_spatial_optimizer_steps') != dict(attempted=step,successful=step):
            raise RuntimeError('Only complete finite-update epochs may resume')
        if len(cp.get('optimizer_states',[])) != 1 or len(cp.get('lr_schedulers',[])) != 1:
            raise RuntimeError('Missing optimizer/scheduler')
        opt = cp['optimizer_states'][0]
        rates = dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
        if (not opt.get('state') or [g['name'] for g in opt['param_groups']] != list(rates)
                or {g['name']:g['lr'] for g in opt['param_groups']} != rates or cp['lr_schedulers'][0]['last_epoch'] != step):
            raise RuntimeError('Optimizer state/groups/schedule changed')
        for key,count in [('epoch_loop.batch_progress',1536),('epoch_loop.val_loop.batch_progress',370)]:
            p = cp['loops']['fit_loop'][key]
            if not p['is_last_batch'] or any(p['current'][k] != count for k in ('ready','started','processed','completed')):
                raise RuntimeError('Incomplete epoch loops')
        if path in bests and epoch%cfg['full_validation_every']:
            raise RuntimeError('Best must be selected on a full-image validation epoch')
        rows.append((epoch,path==last,path,cp))
    epoch,_,path,cp = max(rows,key=lambda r:r[:2])
    if bests: validate_best_bookkeeping(cp,directory)
    elif epoch >= cfg['full_validation_every']: raise RuntimeError('Missing full-image best')
    done = directory/'training_complete.json'
    if done.exists() and (epoch != cfg['epochs'] or json.loads(done.read_text()).get('completed_epochs') != epoch):
        raise RuntimeError('Completion marker disagrees')
    return path,epoch == cfg['epochs']


def preparation_report(output, arms):
    records = []
    for arm in arms:
        path = output/arm/'preparation/report.json'
        if path.exists():
            r = json.loads(path.read_text())
            records.append(dict(arm=arm,passed=r['passed'],extra_updates=r['fitting_updates_executed'],
                best_additional_step=r['best_additional_step'],**r['after_fit']['task_delta_psnr']))
    atomic_json(output/'preparation_comparison.json',records)
    print(json.dumps(records,ensure_ascii=False,indent=2),flush=True)


def main():
    args = parser().parse_args(); output = ROOT/'experiment_results/star_encoder_transfer'/args.tag
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs < 1
            or not 1 <= args.full_validation_every <= args.epochs
            or len(set(args.arms)) != len(args.arms) or len(set(args.which)) != len(args.which)):
        raise ValueError('Invalid identity/budget/duplicate selection')
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr,args.backbone_lr,args.new_module_lr,args.prepare_lr,args.init_tolerance)):
        raise ValueError('Invalid rates/tolerance')
    if min(args.prepare_max_steps,args.prepare_check_every,args.prepare_per_task,args.audit_per_task) < 1:
        raise ValueError('Invalid fitting budget')
    if args.phase == 'report':
        if not args.dry_run: preparation_report(output,args.arms); base.report(output,args.arms)
        return
    if args.phase == 'evaluate':
        jobs = []
        for arm in args.arms:
            cfg = json.loads((output/arm/'configuration.json').read_text())
            if (cfg['source_sha256'] != source_digest()
                    or cfg['run_name'] != f'{args.tag}-{arm}-{args.epochs}-seed20261013'):
                raise RuntimeError('Evaluation source/run identity differs')
            jobs.append(cfg)
    else:
        warm = inspect_warm(args.warm_checkpoint,args.source)
        jobs = [configuration(args,arm,warm) for arm in args.arms]
    for cfg in jobs:
        path = Path(cfg['report_directory'])/'configuration.json'
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise RuntimeError('Signed recipe changed; use a new tag')
    def execute():
        if args.phase == 'evaluate':
            for cfg in jobs:
                for argv in base.evaluation_commands(args,cfg):
                    argv[3] = 'experiments.star_encoder_transfer.evaluate'
                    print(shlex.join(argv),flush=True)
                    if not args.dry_run: ensure_gpu_idle(); subprocess.run(argv,cwd=ROOT,check=True)
            return
        ready = []
        for cfg in jobs:
            path = Path(cfg['report_directory'])/'configuration.json'
            resume,complete = checkpoint_status(cfg,ROOT/'experiment_checkpoints'/cfg['run_name'])
            print(f'{cfg["arm"]}: {cfg["replacement_scope"]}, {cfg["fitting_method"]}, warm best step{cfg["warm_best_step"]}, '
                  f'fixed extra fitting updates {cfg["prepare_max_steps"]}.',flush=True)
            print('Formal training only with --phase train: '+shlex.join(command(cfg,path,resume)),flush=True)
            if args.dry_run: continue
            if args.device == 'cuda': ensure_gpu_idle()
            if args.phase != 'audit': atomic_json(path,cfg)
            from .prepare import run
            weight = run(cfg,args.device,audit_only=args.phase == 'audit')
            ready.append((cfg,path,resume,complete,weight))
        if args.dry_run or args.phase == 'audit': return
        preparation_report(output,args.arms)
        failures = [cfg['arm'] for cfg,_,_,_,weight in ready if weight is None]
        if failures:
            print('Preparation comparison finished. Not ready: '+', '.join(failures)+'. No formal training started.',flush=True)
            raise SystemExit(2)
        if args.phase == 'train':
            for cfg,path,resume,complete,_ in ready:
                if complete: continue
                ensure_gpu_idle(); subprocess.run(command(cfg,path,resume),cwd=ROOT,check=True)
            base.report(output,args.arms)
    if args.dry_run:
        execute(); print('Dry run only; no fitting, inference, training or output files.'); return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); execute()


if __name__ == '__main__':
    main()
