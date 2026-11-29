"""Offline primary-decoder replacement with QuReC query reconstruction and local/global calibration."""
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
from experiments.structure_matching.run import train_command as common_command
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.value_source import run as test_helpers
from experiments.value_source_resume import validate_best_bookkeeping
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .model import ARMS,TARGET
from .runtime import ROOT,VARIANTS,source_digest,training_data_digest


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='qurec-main-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['guided','calibrated','lg','control'])
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--replacement-updates',type=int,default=1536)
    p.add_argument('--matching-weight',type=float,default=.01)
    p.add_argument('--balance-weight',type=float,default=.001)
    p.add_argument('--auxiliary-gradient-fraction',type=float,default=.1)
    p.add_argument('--diagnose-per-task',type=int,default=1)
    p.add_argument('--diagnose-device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--phase',choices=('train','evaluate','all','report','diagnose'),default='train')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--lr',type=float,default=5e-6)
    p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--audit-per-task',type=int,default=8)
    p.add_argument('--init-ckpt',type=Path)
    p.add_argument('--init-choice',choices=('best','last'),default='best')
    p.add_argument('--official',type=Path,default=ROOT/'ckpt/adair5d.ckpt')
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--tasks',nargs='+',choices=('enhance','denoise','derain','dehaze','deblur'),
                   default=['enhance','denoise','derain','dehaze','deblur'])
    p.add_argument('--gopro-samples',type=int,choices=(0,100),default=0)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    return p


def configuration(args,arm,code,data,official):
    cfg=dict(version=1,arm=arm,epochs=args.epochs,run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        official=str(args.official.resolve()),official_sha256=official,source_sha256=code,training_data_sha256=data,
        precision=args.precision,lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        report_directory=str(ROOT/'experiment_results/qurec_main'/args.tag/arm),audit_per_task=args.audit_per_task,
        recipe='original_profile; 3072 samples; crop192; batch2/accumulate4; seed20261013; val0.1',
        loss='final_L1+image_mean_matching+small_ST_balance' if arm=='guided' else 'final_L1_only',schedule='constant peaks; no warmup/decay',
        activation_checkpointing='all original TransformerBlocks except decoder_level1.2; chunked CPB MLP checkpointing',
        initial_checkpoint=str(args.init_ckpt.resolve()),initial_sha256=args.initial_info['sha256'],
        initial_epoch=args.initial_info['epoch'],initial_run=args.initial_info['run_name'],
        carrier_source_sha256=args.initial_info['source_sha256'],target=TARGET,
        replacement_updates=args.replacement_updates,matching_weight=args.matching_weight if arm=='guided' else 0.,
        balance_weight=args.balance_weight if arm=='guided' else 0.,auxiliary_gradient_fraction=args.auxiliary_gradient_fraction,
        backbone='all original encoder/latent/decoder and trained cross-context; legacy target attention frozen in replacement arms',
        source='trained cross carrier; no Star/full-resolution encoder-B additions; source frequency masks and GDFNs unchanged',
        operator='original transposed channel attention' if arm=='control' else 'QuReC-style spatial local-global joint-softmax attention: '+arm,
        migration='pointwise QKV transfer, zero output map; finite legacy-to-replacement bridge; alpha1 executes only new attention; fresh Adam for every arm',
        global_policy='pool min(H//2,7) by min(W//2,7); bounded native-image memory; PyTorch local3x3; original continuous position MLP',
        prototypes='frozen CLIP ViT-B/32 Noise/Rain/Haze/Blur/Lowlight, stored in model only in guided arm',
        selection='five-family mean PSNR gain; no task gates; final best only alpha1 architecture',
        controls='control/lg/calibrated/guided same carrier and budget; guided adds prototypes+weak matching/balance; not capacity matched',
        test_policy='test24/74 diagnostic only; labels only train weak semantics; inference only degraded image')
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def train_command(cfg,path,resume=None):
    command=common_command({**cfg,'arm':'conv'},path,resume)
    command[3]='experiments.qurec_main.train'
    command[command.index('--model-variant')+1]=VARIANTS[cfg['arm']]
    command[command.index('--cart-backbone-scope')+1]='all'
    if resume is None:command[command.index('--init-backbone')+1]=cfg['initial_checkpoint']
    return command


def checkpoint_status(cfg,directory):
    directory=Path(directory);last=directory/'last.ckpt';best=list(directory.glob('best-balanced-*.ckpt'))
    if len(best)>1:raise RuntimeError('Multiple balanced-best files')
    paths=([last] if last.is_file() else [])+best
    if not paths:
        if list(directory.glob('*.ckpt')) or (directory/'training_complete.json').exists():raise RuntimeError('Unsupported partial snapshots')
        return None,False
    candidates=[]
    for path in paths:
        cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True);hp=cp['hyper_parameters']
        epoch=cp['epoch']+1;step=epoch*384
        if hp.get('study_configuration')!=cfg or hp.get('qurec_main_version')!=1:raise RuntimeError('Configuration/version changed')
        if not 1<=epoch<=cfg['epochs'] or cp['global_step']!=step or cp.get('context_spatial_optimizer_steps')!=dict(attempted=step,successful=step):
            raise RuntimeError('Only complete finite-update epochs may resume')
        if len(cp.get('optimizer_states',[]))!=1 or len(cp.get('lr_schedulers',[]))!=1 or cp['lr_schedulers'][0]['last_epoch']!=step:
            raise RuntimeError('Optimizer/scheduler state incomplete')
        optimizer=cp['optimizer_states'][0]
        expected=dict(frequency_shared=cfg['lr'])
        if cfg['arm']!='control':expected['new_modules']=cfg['new_module_lr']
        expected['main_backbone']=cfg['backbone_lr']
        if not optimizer.get('state') or [g['name'] for g in optimizer['param_groups']]!=list(expected):raise RuntimeError('Optimizer moments/groups changed')
        if {g['name']:g['lr'] for g in optimizer['param_groups']}!=expected:raise RuntimeError('Learning rates changed')
        fit=cp['loops']['fit_loop']
        for key,count in [('epoch_loop.batch_progress',1536),('epoch_loop.val_loop.batch_progress',570)]:
            progress=fit[key]
            if not progress['is_last_batch'] or any(progress['current'][part]!=count for part in ('ready','started','processed','completed')):
                raise RuntimeError('Train/validation epoch is incomplete')
        pure=cfg['arm']=='control'
        if not pure:
            alpha=float(cp['state_dict']['net.'+TARGET+'.replacement_progress'])
            expected_alpha=min(1.,step/cfg['replacement_updates'])
            if abs(alpha-expected_alpha)>1e-6:raise RuntimeError('Replacement progress differs from optimizer counters')
            pure=alpha==1.
        if path in best and not pure:raise RuntimeError('A migration snapshot cannot be the final balanced best')
        candidates.append((epoch,path==last,path,cp,pure))
    epoch,_,path,cp,pure=max(candidates,key=lambda row:row[:2])
    if best:validate_best_bookkeeping(cp,directory)
    else:
        states=[s for s in cp.get('callbacks',{}).values() if s.get('monitor')=='val_score']
        if pure or len(states)!=1 or states[0].get('best_model_path'):raise RuntimeError('Missing eligible best snapshot')
    done=directory/'training_complete.json'
    if done.exists() and (epoch!=cfg['epochs'] or json.loads(done.read_text()).get('completed_epochs')!=epoch):
        raise RuntimeError('Completion marker disagrees with checkpoint')
    print(f'Resume {cfg["arm"]}: epoch{epoch}, step{cp["global_step"]}, pure={pure}, {path.name}',flush=True)
    return path,epoch==cfg['epochs']


def evaluation_commands(args,cfg,output):
    previous=test_helpers.VARIANTS;test_helpers.VARIANTS=VARIANTS
    try:commands=test_helpers.evaluation_commands(args,cfg,output)
    finally:test_helpers.VARIANTS=previous
    for command in commands:command[3]='experiments.qurec_main.evaluate'
    return commands


def report(output,arms):
    from evaluate_experiment import write_csv
    validation=[];tests=[]
    for arm in arms:
        rows=[json.loads(p.read_text()) for p in (output/arm).glob('validation-*.json')]
        eligible=[r for r in rows if r['eligible_for_selection']]
        if eligible:
            best=max(eligible,key=lambda r:r['score'])
            validation.append(dict(arm=arm,best_epoch=best['epoch'],score=best['score'],eligible_epochs=len(eligible),
                **{task:best['deltas'][task] for task in ('denoise','derain','dehaze','deblur','enhance')}))
        for path in (output/'evaluations'/VARIANTS[arm]).glob('*/summary_metrics.csv'):
            for row in csv.DictReader(path.open(newline='')):
                if row['dataset']!='macro_average':tests.append(dict(arm=arm,scope=path.parent.name,**row))
    if validation:write_csv(output/'validation_comparison.csv',validation,list(validation[0]))
    if tests:write_csv(output/'test_comparison.csv',tests,list(tests[0]))
    print(json.dumps(dict(validation=validation,test=tests),indent=2),flush=True)


def main():
    args=parser().parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag) or args.epochs<1 or args.audit_per_task<1:
        raise ValueError('Invalid tag/epochs/audit count')
    if len(set(args.arms))!=len(args.arms) or len(set(args.tasks))!=len(args.tasks):raise ValueError('Duplicate arms/tasks')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.backbone_lr,args.new_module_lr)):
        raise ValueError('Invalid learning rate')
    if not 1<=args.replacement_updates<=args.epochs*384:raise ValueError('Replacement must finish within budget')
    if any(not math.isfinite(v) or v<0 for v in (args.matching_weight,args.balance_weight)) or args.diagnose_per_task<1:raise ValueError('Invalid auxiliary weights/sample count')
    if not 0<args.auxiliary_gradient_fraction<=1:raise ValueError('Invalid auxiliary gradient budget')
    output=ROOT/'experiment_results/qurec_main'/args.tag
    if args.phase=='report':
        if not args.dry_run:report(output,args.arms)
        return
    if args.preflight_only and args.phase not in ('train','all'):raise ValueError('Preflight applies to training only')
    if args.phase=='evaluate':
        for arm in args.arms:
            test_helpers.best_checkpoint(dict(arm=arm,run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013'))
    from .prepare_prototypes import prepare
    if not args.dry_run:prepare()
    from experiments.highres_structure.initialization import resolve_initialization
    args.init_ckpt,args.initial_info=resolve_initialization(args.init_ckpt,args.init_choice)
    code,data,official=source_digest(),training_data_digest(),file_digest(args.official)
    if args.initial_info['training_data_sha256']!=data:raise RuntimeError('Carrier training data differs from the current reduced study')
    jobs=[configuration(args,arm,code,data,official) for arm in args.arms]
    if args.phase=='diagnose':
        if args.dry_run:print('Would run fixed validation-source initialization diagnosis only.');return
        from .diagnose import run as diagnose
        diagnose(jobs,output/'initialization_audit.json',args.diagnose_per_task,args.diagnose_device);return
    # Check all signed recipes before starting the first arm.
    for cfg in jobs:
        path=Path(cfg['report_directory'])/'configuration.json'
        if path.exists() and json.loads(path.read_text())!=cfg:
            raise RuntimeError(f'Configuration changed: {path}; use a new tag')
    def execute():
        for cfg in jobs:
            path=Path(cfg['report_directory'])/'configuration.json'
            directory=ROOT/'experiment_checkpoints'/cfg['run_name']
            if args.phase in ('train','all'):
                resume,complete=checkpoint_status(cfg,directory)
                command=train_command(cfg,path,resume);print(shlex.join(command),flush=True)
                if not args.dry_run and not complete:
                    ensure_gpu_idle();atomic_json(path,cfg);subprocess.run(command,cwd=ROOT,check=True)
            if args.phase in ('evaluate','all'):
                if args.dry_run and not list(directory.glob('best-balanced-*.ckpt')):
                    print(f'EVAL after training: {cfg["arm"]}; save PNGs; full standard sets; '
                          f'GoPro={args.gopro_samples or "full"}',flush=True)
                else:
                    for command in evaluation_commands(args,cfg,output):
                        print(shlex.join(command),flush=True)
                        if not args.dry_run:ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)
            if not args.dry_run:report(output,args.arms)
    if args.dry_run:
        if args.preflight_only:print('Would check synthetic GPU batches only.')
        else:execute()
        print('Dry run only; no training, inference or writes.');return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase in ('train','all'):
            from .preflight import protocol,run as preflight
            path=output/'preflight.json';proof=json.loads(path.read_text()) if path.exists() else {}
            if not proof.get('passed') or proof.get('protocol')!=protocol(jobs[0]) or not set(args.arms).issubset({r['arm'] for r in proof.get('records',[])}):
                ensure_gpu_idle();preflight(jobs,path)
            if args.preflight_only:print('Preflight only; no formal training.');return
        if args.phase in ('train','all'):
            from .diagnose import run as diagnose
            path=output/'initialization_audit.json'
            proof=json.loads(path.read_text()) if path.exists() else {}
            if proof.get('source_sha256')!=code or proof.get('initial_sha256')!=args.initial_info['sha256'] or not set(args.arms).issubset(set(proof.get('arms',[]))):
                diagnose(jobs,path,args.diagnose_per_task,'cuda')
        execute()


if __name__=='__main__':main()
