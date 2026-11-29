"""Selected E2 Star continuation versus full E2 and DFFN-only expansion."""
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import torch
from experiments.star_encoder import run as base
from experiments.multiscale_tksa import run as commands
from experiments.multiscale_tksa.data import TASKS
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.value_source_resume import validate_best_bookkeeping
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .runtime import ROOT, VARIANTS, DEFAULT_SOURCE, source_digest, training_data_digest
from .model import ARMS
from .prepare import run as prepare, paths, check_prepared, accept_initialization


def parser():
    p = base.parser(); p.description = __doc__
    for action in p._actions:
        if action.dest == 'arms':
            action.choices = ARMS
    for action in list(p._actions):
        if action.dest in ('prepare_min_steps','prepare_patience'):
            p._remove_action(action)
            for group in p._action_groups:
                if action in group._group_actions:
                    group._group_actions.remove(action)
            for option in action.option_strings:
                p._option_string_actions.pop(option,None)
    p.set_defaults(source=DEFAULT_SOURCE,tag='e2-star-expansion-v1',arms=['full','dffn'],prepare_max_steps=1024)
    p.add_argument('--prepare-precision',choices=('32-true','bf16-mixed'),default='32-true')
    p.add_argument('--accept-initialization',action='store_true',
                   help='Explicitly accept failed migration audit; its failed report remains unchanged.')
    return p


def inspect_source(path, data_sha):
    cp = torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    hp = cp['hyper_parameters']; old = hp.get('study_configuration',{})
    epoch = cp['epoch']+1; steps = epoch*384; state = cp['state_dict']
    if (hp.get('model_variant') != 'cart_ablation_star_encoder_transfer_l2_joint'
            or hp.get('star_transfer_version') != 1 or old.get('arm') != 'l2_joint'
            or int(state.get('net._star_transfer_arm',-1)) != 3
            or int(state.get('net._star_transfer_version',0)) != 1):
        raise RuntimeError('Source must be the trained selected L2-joint Star encoder')
    if (cp.get('global_step') != steps
            or cp.get('context_spatial_optimizer_steps') != dict(attempted=steps,successful=steps)):
        raise RuntimeError('Source must contain a complete finite-update epoch')
    if old.get('training_data_sha256') != data_sha:
        raise RuntimeError('Reduced training data differs from the selected source')
    official = Path(hp['reference_backbone']).resolve()
    if file_digest(official) != old['official_sha256']:
        raise RuntimeError('Official metric reference changed')
    return dict(source_epoch=old['source_epoch']+epoch,source_completed_epochs=epoch,
        parent_sampler_offset=old['source_epoch'],official_checkpoint=str(official),official_sha256=old['official_sha256'])


def configuration(args, arm, common=None):
    data_sha, code_sha = common or (training_data_digest(),source_digest())
    cfg = dict(version=1,e2_expansion_version=1,arm=arm,epochs=args.epochs,
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        **inspect_source(args.source,data_sha),source_checkpoint=str(args.source.resolve()),
        source_checkpoint_sha256=file_digest(args.source),source_sha256=code_sha,training_data_sha256=data_sha,
        report_directory=str(ROOT/'experiment_results/e2_star_expansion'/args.tag/arm),
        precision=args.precision,lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        seed=20261013,patch_size=192,batch_size=2,accumulation=4,samples_per_epoch=3072,updates_per_epoch=384,
        validation_cases=370,train_tasks=list(TASKS),validation_tasks=list(TASKS),denoise_sigma=25,
        five_task_profile='uniform_five',sampling='equal20% five tasks; deterministic continuation of sampler epochs',
        backbone_scope='all',frequency_scope='frequency',loss='final_L1_only',
        full_validation_every=args.full_validation_every,audit_per_task=args.audit_per_task,
        prepare_lr=args.prepare_lr,prepare_max_steps=args.prepare_max_steps,prepare_check_every=args.prepare_check_every,
        prepare_per_task=args.prepare_per_task,prepare_precision=args.prepare_precision,init_tolerance=args.init_tolerance,
        architecture=dict(baseline='retain E2 last two StarBlocks; no new operator',
                          full='retain E2 last two StarBlocks; replace first four whole MDTA+GDFN blocks with StarBlocks',
                          dffn='retain E2 last two StarBlocks; first four retain MDTA, replace GDFN with filtered GDFN')[arm],
        preserved='E1/E3/latent/decoder/FreRefine/three trained soft masks/single decoder TKSA unchanged at initialization',
        optimizer='fresh AdamW at changed-architecture branch start; native resume restores all moments and sampler offset',
        lr_schedule='constant group peaks; no automatic stopping/decay',
        selection='fixed208 full-image training holdout FP32 five-task equal mean PSNR delta vs official, every5 by default',
        migration='full: bounded joint feature fitting on training images, only new four blocks; baseline/dffn: zero fitting updates',
        controls='common selected Star source and formal budget; full has extra fitting compute, recorded separately',
        reporting='370 fixed crop PSNR/SSIM every epoch; five-epoch windows; best and last only',
        initialization_policy='small heldout task-mean .15dB gate; optional explicit acceptance, never silently waived')
    cfg['study_fingerprint'] = protocol_digest(cfg)
    return cfg


def command(cfg,path,resume=None):
    argv = commands.command({**cfg,'arm':'single'},path,resume)
    argv[3] = 'experiments.e2_star_expansion.train'
    argv[argv.index('--model-variant')+1] = VARIANTS[cfg['arm']]
    argv[argv.index('--cart-backbone-scope')+1] = 'all'
    if resume is None:
        argv[argv.index('--init-backbone')+1] = str(paths(cfg)[1])
    return argv


def checkpoint_status(cfg,directory):
    directory = Path(directory); last = directory/'last.ckpt'; bests = list(directory.glob('best-balanced-*.ckpt'))
    if len(bests) > 1:
        raise RuntimeError('Multiple balanced best snapshots')
    candidates = ([last] if last.exists() else [])+bests
    if not candidates:
        if list(directory.glob('*.ckpt')) or (directory/'training_complete.json').exists():
            raise RuntimeError('Unsupported partial checkpoint directory')
        return None,False
    rows = []
    for path in candidates:
        cp = torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        hp = cp['hyper_parameters']; epoch = cp['epoch']+1; step = epoch*384
        if hp.get('e2_expansion_version') != 1 or hp.get('study_configuration') != cfg:
            raise RuntimeError('Training source/configuration changed')
        if (hp.get('model_variant') != VARIANTS[cfg['arm']]
                or int(cp['state_dict'].get('net._e2_expansion_arm',-1)) != ARMS.index(cfg['arm'])
                or int(cp['state_dict'].get('net._e2_expansion_version',0)) != 1):
            raise RuntimeError('Checkpoint model arm/version differs')
        if (not 1 <= epoch <= cfg['epochs'] or cp.get('global_step') != step
                or cp.get('context_spatial_optimizer_steps') != dict(attempted=step,successful=step)):
            raise RuntimeError('Only complete finite-update epochs may resume')
        if len(cp.get('optimizer_states',[])) != 1 or len(cp.get('lr_schedulers',[])) != 1:
            raise RuntimeError('Missing optimizer/scheduler')
        opt = cp['optimizer_states'][0]
        rates = dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
        if (not opt.get('state') or [g['name'] for g in opt['param_groups']] != list(rates)
                or {g['name']:g['lr'] for g in opt['param_groups']} != rates
                or cp['lr_schedulers'][0]['last_epoch'] != step):
            raise RuntimeError('Optimizer groups/moments/schedule changed')
        for key,count in [('epoch_loop.batch_progress',1536),('epoch_loop.val_loop.batch_progress',370)]:
            progress = cp['loops']['fit_loop'][key]
            if not progress['is_last_batch'] or any(progress['current'][k] != count for k in ('ready','started','processed','completed')):
                raise RuntimeError('Incomplete epoch loops; do not silently skip a partial epoch')
        if path in bests and epoch%cfg['full_validation_every']:
            raise RuntimeError('Best must have full-image selection metrics')
        rows.append((epoch,path == last,path,cp))
    epoch,_,path,cp = max(rows,key=lambda r:r[:2])
    if bests:
        validate_best_bookkeeping(cp,directory)
    elif epoch >= cfg['full_validation_every']:
        raise RuntimeError('Missing full-validation selected best')
    done = directory/'training_complete.json'
    if done.exists() and (epoch != cfg['epochs'] or json.loads(done.read_text()).get('completed_epochs') != epoch):
        raise RuntimeError('Completion marker disagrees with saved epoch')
    return path,epoch == cfg['epochs']


def main():
    args = parser().parse_args()
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs < 1
            or not 1 <= args.full_validation_every <= args.epochs
            or len(set(args.arms)) != len(args.arms) or len(set(args.which)) != len(args.which)):
        raise ValueError('Invalid identity/budget/duplicate selection')
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr,args.backbone_lr,args.new_module_lr,args.prepare_lr,args.init_tolerance)):
        raise ValueError('Invalid learning rate/tolerance')
    if min(args.prepare_max_steps,args.prepare_check_every,args.prepare_per_task,args.audit_per_task) < 1:
        raise ValueError('Invalid fitting budget')
    output = ROOT/'experiment_results/e2_star_expansion'/args.tag
    if args.phase == 'report':
        if not args.dry_run:
            base.report(output,args.arms)
        return
    common = training_data_digest(),source_digest()
    jobs = [configuration(args,arm,common) for arm in args.arms]
    for cfg in jobs:
        path = Path(cfg['report_directory'])/'configuration.json'
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise RuntimeError('Signed recipe changed; use a new tag')

    def execute():
        for cfg in jobs:
            path = Path(cfg['report_directory'])/'configuration.json'
            if args.phase == 'evaluate':
                if not path.is_file():
                    raise RuntimeError('Missing training configuration')
                for argv in base.evaluation_commands(args,cfg):
                    argv[3] = 'experiments.e2_star_expansion.evaluate'
                    print(shlex.join(argv),flush=True)
                    if not args.dry_run:
                        ensure_gpu_idle(); subprocess.run(argv,cwd=ROOT,check=True)
                continue
            resume,complete = checkpoint_status(cfg,ROOT/'experiment_checkpoints'/cfg['run_name'])
            argv = command(cfg,path,resume)
            print(f'{cfg["arm"]}: source completed {cfg["source_completed_epochs"]}; sampler starts {cfg["source_epoch"]}; '
                  f'1536 batches / 384 updates each epoch.\n'+shlex.join(argv),flush=True)
            if args.dry_run or (args.phase == 'train' and complete):
                continue
            if args.device == 'cuda' or args.phase == 'train':
                ensure_gpu_idle()
            if args.phase != 'audit':
                atomic_json(path,cfg)
            prepare(cfg,args.device,audit_only=args.phase == 'audit')
            if args.phase != 'train':
                continue
            if args.accept_initialization:
                accept_initialization(cfg)
            if not check_prepared(cfg):
                raise RuntimeError('Initialization audit failed; inspect preparation/report.json. '
                                   'No formal training started; explicit --accept-initialization is available.')
            ensure_gpu_idle(); subprocess.run(argv,cwd=ROOT,check=True)
            base.report(output,args.arms)
    if args.dry_run:
        execute(); print('Dry run only: no fitting, training, inference or writes.',flush=True)
        return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute()


if __name__ == '__main__':
    main()
