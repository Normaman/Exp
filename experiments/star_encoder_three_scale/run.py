"""Offline three-scale Star encoder preparation, restoration training and tests."""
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
from utils.evaluation_progress import atomic_json,protocol_digest
from .runtime import ROOT,VARIANTS,source_digest
from .prepare import run as prepare,check_prepared,accept_initialization,paths


def parser():
    p = base.parser()
    p.description = __doc__
    for action in list(p._actions):
        if action.dest == 'arms':
            action.choices = ('star',)
        if action.dest in ('prepare_min_steps','prepare_patience'):
            p._remove_action(action)
            for group in p._action_groups:
                if action in group._group_actions:
                    group._group_actions.remove(action)
            for option in action.option_strings:
                p._option_string_actions.pop(option,None)
    p.set_defaults(tag='star-three-scale-v1',arms=['star'],phase='prepare',prepare_min_steps=0,prepare_patience=0)
    p.add_argument('--prepare-precision',choices=('32-true','bf16-mixed'),default='32-true')
    p.add_argument('--accept-initialization',action='store_true',
                   help='Explicitly accept the selected prepared weights even if the 0.15 dB audit failed; preserves failed report.')
    return p


def configuration(args):
    cfg = base.configuration(args,'star')
    cfg.pop('study_fingerprint')
    for key in ('prepare_min_steps','prepare_patience'):
        cfg.pop(key)
    cfg.update(source_sha256=source_digest(),star_three_scale_version=1,
        report_directory=str(ROOT/'experiment_results/star_encoder_three_scale'/args.tag/'star'),
        targets=['encoder_level1.2','encoder_level1.3','encoder_level2.4','encoder_level2.5','encoder_level3.4','encoder_level3.5'],
        architecture='six main encoder StarBlocks: last two blocks at each of three encoder scales; latent unchanged',
        fitting_method='joint',prepare_precision=args.prepare_precision,
        migration='fresh complete soft-TKSA source; same-block Q/V and GDFN transfer; joint student encoder prefix fitting; no warm fitted checkpoint',
        preparation_budget='fixed extra feature-fitting updates; no automatic patience/early pass stopping',
        fitting_objective='per-example teacher residual-normalized feature MSE at six blocks; no GT/output reconstruction target',
        controls='compare with single-scale only after accounting for different fitting budgets; same formal training/data/LRs',
        initialization_policy='0.15 dB task-mean crop gate; failed result retained; optional explicit --accept-initialization recorded separately')
    cfg['study_fingerprint'] = protocol_digest(cfg)
    return cfg


def command(cfg,path,resume=None):
    argv = base.command(cfg,path,resume)
    argv[3] = 'experiments.star_encoder_three_scale.train'
    argv[argv.index('--model-variant')+1] = VARIANTS['star']
    return argv


def checkpoint_status(cfg,directory):
    resume,complete = base.checkpoint_status(cfg,directory)
    if resume:
        cp = torch.load(resume,map_location='cpu',weights_only=False,mmap=True)
        if (cp['hyper_parameters'].get('star_three_scale_version') != 1
                or int(cp['state_dict'].get('net._star_three_scale_version',0)) != 1):
            raise RuntimeError('Not a three-scale training checkpoint')
    return resume,complete


def main():
    args = parser().parse_args()
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs < 1
            or not 1 <= args.full_validation_every <= args.epochs
            or args.arms != ['star'] or len(set(args.which)) != len(args.which)):
        raise ValueError('Invalid identity/budget/selection')
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr,args.backbone_lr,args.new_module_lr,args.prepare_lr,args.init_tolerance)):
        raise ValueError('Invalid learning rate/tolerance')
    if min(args.prepare_max_steps,args.prepare_check_every,args.prepare_per_task,args.audit_per_task) < 1:
        raise ValueError('Invalid fitting budget')
    cfg = configuration(args); output = Path(cfg['report_directory']); path = output/'configuration.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError('Signed recipe changed; use a new tag')
    if args.phase == 'report':
        if not args.dry_run:
            base.report(output.parent,['star'])
            report = paths(cfg)[2]
            if report.exists():
                print(report.read_text(),flush=True)
        return
    if args.phase == 'evaluate':
        if not path.exists():
            raise RuntimeError('Missing three-scale configuration')
        commands = base.evaluation_commands(args,cfg)
        for argv in commands:
            argv[3] = 'experiments.star_encoder_three_scale.evaluate'
    else:
        resume,complete = checkpoint_status(cfg,ROOT/'experiment_checkpoints'/cfg['run_name'])
        commands = [] if complete else [command(cfg,path,resume)]
    for argv in commands:
        print(shlex.join(argv),flush=True)
    if args.dry_run:
        print('Dry run only; no fitting, inference, training or writes.',flush=True)
        return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase == 'evaluate':
            for argv in commands:
                ensure_gpu_idle(); subprocess.run(argv,cwd=ROOT,check=True)
            return
        if args.phase == 'train' and complete:
            print('Formal training already complete.',flush=True)
            return
        if args.device == 'cuda':
            ensure_gpu_idle()
        if args.phase != 'audit':
            atomic_json(path,cfg)
        prepare(cfg,args.device,audit_only=args.phase == 'audit')
        if args.phase != 'train':
            return
        if args.accept_initialization:
            accept_initialization(cfg)
        if not check_prepared(cfg):
            print('Preparation completed but migration gate failed. Formal training not started. '
                  'Inspect preparation/report.json; --accept-initialization explicitly accepts this selected state.',flush=True)
            raise SystemExit(2)
        for argv in commands:
            ensure_gpu_idle(); subprocess.run(argv,cwd=ROOT,check=True)
        base.report(output.parent,['star'])


if __name__ == '__main__':
    main()
