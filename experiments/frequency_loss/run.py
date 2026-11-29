"""Offline matched L1 / complex FFT-L1 / focal frequency loss study."""
import argparse
import copy
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import torch
from experiments.star_encoder import run as base
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.select_star_encoder_transfer import source_digest as original_digest
from experiments.value_source_resume import validate_best_bookkeeping
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .runtime import ROOT,DEFAULT_SOURCE,VARIANTS,source_digest,training_data_digest
from .losses import ARMS
from .calibrate import calibrate


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--tag',default='frequency-loss-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--phase',choices=('prepare','train','evaluate','report'),default='train')
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--lr',type=float,default=5e-6)
    p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--frequency-scope',choices=('rain_noise','all'),default='rain_noise')
    p.add_argument('--frequency-gradient-ratio',type=float,default=.1)
    p.add_argument('--maximum-frequency-weight',type=float,default=10.)
    p.add_argument('--frequency-warmup-updates',type=int,default=384)
    p.add_argument('--calibration-per-task',type=int,default=4)
    p.add_argument('--calibration-device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--which',nargs='+',choices=('best','last'),default=['best','last'])
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--dry-run',action='store_true')
    return p


def inspect_source(path):
    cp = torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    hp = cp['hyper_parameters'];old = hp['study_configuration'];epoch = cp['epoch']+1
    if (hp.get('star_transfer_version') != 1 or old.get('arm') != 'l2_joint'
            or old.get('source_sha256') != original_digest()
            or old.get('study_fingerprint') != protocol_digest({k:v for k,v in old.items() if k!='study_fingerprint'})
            or old.get('training_data_sha256') != training_data_digest()
            or cp.get('global_step') != epoch*384
            or cp.get('context_spatial_optimizer_steps') != dict(attempted=epoch*384,successful=epoch*384)
            or int(cp['state_dict'].get('net._star_transfer_arm',-1)) != 3):
        raise RuntimeError('Need a complete selected L2-Star training checkpoint with matching source/data')
    return copy.deepcopy(old),epoch


def configurations(args):
    old,epoch = inspect_source(args.source)
    common = copy.deepcopy(old)
    common.pop('study_fingerprint'); common.pop('initialization_decision',None)
    common.update(epochs=args.epochs,source_epoch=old['source_epoch']+epoch,
        source_checkpoint=str(args.source.resolve()),source_checkpoint_sha256=file_digest(args.source),
        source_sha256=source_digest(),training_data_sha256=training_data_digest(),
        frequency_loss_version=1,lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        precision=args.precision,frequency_loss_scope=args.frequency_scope,
        frequency_gradient_ratio=args.frequency_gradient_ratio,maximum_frequency_weight=args.maximum_frequency_weight,
        frequency_warmup_updates=args.frequency_warmup_updates,calibration_per_task=args.calibration_per_task,
        calibration_path=str(ROOT/'experiment_results/frequency_loss'/args.tag/'calibration.json'),
        full_validation_every=5,loss='arm-specific final L1 with optional spectral error',
        optimizer='fresh AdamW in ALL arms; continuation restores native new moments',
        migration='exact native source weights in all arms; no module fitting; architecture unchanged',
        controls='same checkpoint/data order/augmentation/30-epoch default budget/all-scope LR/validation; loss only differs',
        loss_source_epoch=epoch,loss_source_study_fingerprint=old['study_fingerprint'])
    jobs = []
    for arm in args.arms:
        cfg = copy.deepcopy(common)
        cfg.update(arm=arm,run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
            report_directory=str(ROOT/'experiment_results/frequency_loss'/args.tag/arm),
            loss='final_L1_only' if arm=='l1' else 'final_L1_plus_'+arm)
        cfg['study_fingerprint'] = protocol_digest(cfg);jobs.append(cfg)
    return jobs


def command(cfg,path,resume=None):
    argv = base.parent.command({**cfg,'arm':'single'},path,resume)
    argv[3] = 'experiments.frequency_loss.train'
    argv[argv.index('--model-variant')+1] = VARIANTS[cfg['arm']]
    argv[argv.index('--cart-backbone-scope')+1] = 'all'
    if resume is None:argv[argv.index('--init-backbone')+1] = cfg['source_checkpoint']
    return argv


def checkpoint_status(cfg,directory):
    directory = Path(directory);last = directory/'last.ckpt';bests = list(directory.glob('best-balanced-*.ckpt'))
    if len(bests)>1:raise RuntimeError('Multiple loss-study best checkpoints')
    candidates = ([last] if last.exists() else [])+bests
    if not candidates:
        if list(directory.glob('*.ckpt')):raise RuntimeError('Unsupported loss checkpoint names')
        return None,False
    rows = []
    for path in candidates:
        cp = torch.load(path,map_location='cpu',weights_only=False,mmap=True);ep = cp['epoch']+1;step = ep*384
        hp = cp['hyper_parameters']
        if hp.get('frequency_loss_version') != 1 or hp.get('study_configuration') != cfg:
            raise RuntimeError('Loss checkpoint configuration changed')
        if (not 1<=ep<=cfg['epochs'] or cp.get('global_step') != step
                or cp.get('context_spatial_optimizer_steps') != dict(attempted=step,successful=step)
                or int(cp['state_dict'].get('net._star_transfer_arm',-1)) != 3):
            raise RuntimeError('Need complete finite-update loss-study epoch')
        rates = dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
        if len(cp.get('optimizer_states',[]))!=1 or len(cp.get('lr_schedulers',[]))!=1:
            raise RuntimeError('Missing optimizer/scheduler')
        opt = cp['optimizer_states'][0]
        if (not opt['state'] or {g['name']:g['lr'] for g in opt['param_groups']} != rates
                or cp['lr_schedulers'][0]['last_epoch'] != step):raise RuntimeError('Changed AdamW/LR state')
        for key,n in [('epoch_loop.batch_progress',1536),('epoch_loop.val_loop.batch_progress',370)]:
            progress = cp['loops']['fit_loop'][key]
            if not progress['is_last_batch'] or any(progress['current'][k] != n for k in ('ready','started','processed','completed')):
                raise RuntimeError('Incomplete training/validation loops')
        if path in bests and ep%5:raise RuntimeError('Best must come from full-image validation')
        rows.append((ep,path==last,path,cp))
    ep,_,path,cp = max(rows,key=lambda r:r[:2])
    if bests:validate_best_bookkeeping(cp,directory)
    elif ep>=5:raise RuntimeError('Missing full-image best checkpoint')
    return path,ep==cfg['epochs']


def main():
    args = parser().parse_args()
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs<5 or args.epochs%5
            or len(set(args.arms))!=len(args.arms) or len(set(args.which))!=len(args.which)):
        raise ValueError('Use unique arms and an epoch budget divisible by5')
    if min(args.calibration_per_task,args.frequency_warmup_updates)<0 or args.calibration_per_task==0:
        raise ValueError('Invalid calibration/warmup budget')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.backbone_lr,args.new_module_lr,args.frequency_gradient_ratio,args.maximum_frequency_weight)):
        raise ValueError('Invalid rates/gradient ratio')
    output = ROOT/'experiment_results/frequency_loss'/args.tag
    jobs = configurations(args)
    for cfg in jobs:
        p = Path(cfg['report_directory'])/'configuration.json'
        if p.exists() and json.loads(p.read_text()) != cfg:
            raise RuntimeError('Loss recipe changed; use a new tag')
    if args.phase=='report':
        if not args.dry_run:base.report(output,args.arms)
        return
    planned = []
    for cfg in jobs:
        path = Path(cfg['report_directory'])/'configuration.json'
        if args.phase=='evaluate':
            commands = base.evaluation_commands(args,cfg)
            for argv in commands:argv[3]='experiments.frequency_loss.evaluate'
        else:
            resume,complete = checkpoint_status(cfg,ROOT/'experiment_checkpoints'/cfg['run_name'])
            commands = [] if complete else [command(cfg,path,resume)]
        planned.append((cfg,path,commands))
        for argv in commands:print(shlex.join(argv),flush=True)
    if args.dry_run:
        print('Dry run: no calibration, training, inference or output files.',flush=True);return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase!='evaluate':
            if args.calibration_device=='cuda':ensure_gpu_idle()
            calibrate(jobs[0],args.calibration_device)
            for cfg,path,_ in planned:atomic_json(path,cfg)
        if args.phase=='prepare':return
        for cfg,path,commands in planned:
            for argv in commands:
                ensure_gpu_idle();subprocess.run(argv,cwd=ROOT,check=True)
        if args.phase=='train':base.report(output,args.arms)


if __name__=='__main__':main()
