"""Offline all-decoder-scale TKSA + trained soft bands; only sigma25 denoising."""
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
from experiments.value_source_resume import validate_best_bookkeeping
from experiments.value_source import run as test_helpers
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .runtime import ROOT,VARIANTS,source_digest,training_data_digest
from .data import TASKS,family_probabilities

DEFAULT_SOURCE=ROOT/'experiment_checkpoints/soft-tksa-extension-v1-b2-soft-40-seed20261013/best-balanced.ckpt'


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--tag',default='multiscale-tksa-s25-v1')
    p.add_argument('--arm',choices=tuple(VARIANTS),default='all')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--sparse-updates',type=int,default=384)
    p.add_argument('--five-task-profile',choices=('uniform_five','preserve_family'),default='uniform_five')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--phase',choices=('train','evaluate','report'),default='train')
    p.add_argument('--lr',type=float,default=5e-6)
    p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--tasks',nargs='+',choices=('enhance','denoise','derain','dehaze','deblur'),default=['enhance','denoise','derain','dehaze','deblur'])
    p.add_argument('--gopro-samples',type=int,choices=(0,100),default=0)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    return p


def inspect_source(path):
    from experiments.soft_tksa.runtime import source_digest as donor_digest
    cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    hp=cp['hyper_parameters'];old=hp.get('joint_configuration',{});epoch=cp['epoch']+1
    if (hp.get('model_variant')!='cart_ablation_soft_tksa_soft' or old.get('arm')!='soft'
            or old.get('source_sha256')!=donor_digest() or old.get('training_data_sha256')!=training_data_digest()):
        raise RuntimeError('Donor must be complete trained soft-TKSA with matching code/data')
    steps=epoch*384
    if cp.get('global_step')!=steps or cp.get('sparse_attention_optimizer_steps')!=dict(attempted=steps,successful=steps):
        raise RuntimeError('Donor must have a complete finite-update epoch')
    if float(cp['state_dict']['net.decoder_level1.2.attn.sparse_progress'])!=1.:raise RuntimeError('Existing TKSA must be fully enabled')
    official=Path(hp['reference_backbone']).resolve()
    if file_digest(official)!=old['official_sha256']:raise RuntimeError('Official reference changed')
    return dict(source_epoch=epoch,official_checkpoint=str(official),official_sha256=old['official_sha256'])


def configuration(args):
    info=inspect_source(args.source)
    run_name=f'{args.tag}-{args.arm}-{args.epochs}-seed20261013'
    cfg=dict(version=1,arm=args.arm,epochs=args.epochs,run_name=run_name,**info,
        source_checkpoint=str(args.source.resolve()),source_checkpoint_sha256=file_digest(args.source),
        source_sha256=source_digest(),training_data_sha256=training_data_digest(),
        report_directory=str(ROOT/'experiment_results/multiscale_tksa'/args.tag/args.arm),
        precision=args.precision,lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        sparse_updates=args.sparse_updates,seed=20261013,patch_size=192,batch_size=2,accumulation=4,
        samples_per_epoch=3072,updates_per_epoch=384,validation_cases=370,
        train_tasks=list(TASKS),validation_tasks=list(TASKS),denoise_sigma=25,
        five_task_profile=args.five_task_profile,
        family_sampling_probabilities={str(k):v for k,v in family_probabilities(args.five_task_profile).items()},
        sampling='five tasks equal20%' if args.five_task_profile=='uniform_five' else 'original seven-condition family masses; noise mass merged into sigma25',
        architecture='all 16 decoder attention blocks use TKSA' if args.arm=='all' else 'existing single decoder_level1.2 TKSA only',
        preserved='three trained soft frequency masks, existing TKSA and all other donor weights; no RGB/expert/QuReC modules',
        migration='existing TKSA remains 1; new layers start dense and reach full sparsity over sparse_updates',
        optimizer='fresh AdamW for changed architecture/task distribution; native resume restores all new moments',
        backbone_scope='decoder_latent',frequency_scope='frequency',loss='final_L1_only',
        lr_schedule='constant peaks; no automatic stopping or LR decrease',
        selection='mean PSNR delta of five tasks with noise25 only; no task gates; fully sparse checkpoints only',
        reporting='absolute PSNR/SSIM every epoch; two complete five-epoch windows every5',
        activation_checkpointing='all original TransformerBlocks in both arms')
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def command(cfg,path,resume=None):
    argv=[sys.executable,'-u','-m','experiments.multiscale_tksa.train','--study-config',str(path),
        '--model-variant',VARIANTS[cfg['arm']],'--run-name',cfg['run_name'],
        '--reference-backbone',cfg['official_checkpoint'],'--epochs',str(cfg['epochs']),'--seed','20261013',
        '--samples-per-epoch','3072','--sampling-strategy',
        'uniform_restoration' if cfg['five_task_profile']=='uniform_five' else 'original_profile','--de-type',*TASKS,
        '--five-task-profile',cfg['five_task_profile'],
        '--patch-size','192','--batch-size','2','--accumulate-grad-batches','4','--num-workers','2',
        '--precision',cfg['precision'],'--deterministic','warn','--warmup-epochs','0','--warmup-start-lr','0',
        '--lr',str(cfg['lr']),'--cart-backbone-lr',str(cfg['backbone_lr']),'--new-module-lr',str(cfg['new_module_lr']),
        '--cart-backbone-scope','decoder_latent','--cart-train-scope','frequency','--cart-task-weight','0','--cart-balance-weight','0',
        '--validation-fraction','.1','--validation-batch-size','1','--validation-regression-penalty','0','--checkpoint-policy','compact']
    return argv+(['--resume',str(resume)] if resume else ['--init-backbone',cfg['source_checkpoint']])


def checkpoint_status(cfg,directory):
    directory=Path(directory);last=directory/'last.ckpt';bests=list(directory.glob('best-balanced-*.ckpt'))
    if len(bests)>1:raise RuntimeError('Multiple balanced best checkpoints')
    paths=([last] if last.is_file() else [])+bests
    if not paths:
        if list(directory.glob('*.ckpt')) or (directory/'training_complete.json').exists():raise RuntimeError('Unsupported partial checkpoint directory')
        return None,False
    rows=[]
    for path in paths:
        cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True);hp=cp['hyper_parameters']
        epoch=cp['epoch']+1;step=epoch*384
        if hp.get('multiscale_tksa_version')!=1 or hp.get('study_configuration')!=cfg:raise RuntimeError('Resume configuration changed')
        if not 1<=epoch<=cfg['epochs'] or cp.get('global_step')!=step or cp.get('context_spatial_optimizer_steps')!=dict(attempted=step,successful=step):
            raise RuntimeError('Only complete finite-update epochs may resume')
        expected=min(1.,step/cfg['sparse_updates']) if cfg['arm']=='all' else 1.
        if abs(float(cp['state_dict']['net._multiscale_progress'])-expected)>1e-6:raise RuntimeError('Sparse progress differs from counters')
        if path in bests and expected!=1.:raise RuntimeError('Best must be fully sparse')
        if len(cp.get('optimizer_states',[]))!=1 or len(cp.get('lr_schedulers',[]))!=1:raise RuntimeError('Missing optimizer/scheduler')
        optimizer=cp['optimizer_states'][0]
        rates=dict(frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'],main_backbone=cfg['backbone_lr'])
        if (not optimizer.get('state') or [g['name'] for g in optimizer['param_groups']]!=list(rates)
                or {g['name']:g['lr'] for g in optimizer['param_groups']}!=rates or cp['lr_schedulers'][0]['last_epoch']!=step):
            raise RuntimeError('Optimizer groups, moments or schedule changed')
        fit=cp['loops']['fit_loop']
        for key,count in [('epoch_loop.batch_progress',1536),('epoch_loop.val_loop.batch_progress',cfg['validation_cases'])]:
            p=fit[key]
            if not p['is_last_batch'] or any(p['current'][part]!=count for part in ('ready','started','processed','completed')):
                raise RuntimeError('Incomplete train/validation loop')
        rows.append((epoch,path==last,path,cp,expected))
    epoch,_,path,cp,progress=max(rows,key=lambda row:row[:2])
    if bests:validate_best_bookkeeping(cp,directory)
    else:
        states=[v for v in cp.get('callbacks',{}).values() if v.get('monitor')=='val_score']
        if progress==1. or len(states)!=1 or states[0].get('best_model_path'):raise RuntimeError('Missing eligible best')
    done=directory/'training_complete.json'
    if done.exists() and (epoch!=cfg['epochs'] or json.loads(done.read_text())['completed_epochs']!=epoch):raise RuntimeError('Completion marker disagrees')
    print(f'Native resume: completed {epoch}, successful updates {epoch*384}, {path.name}',flush=True)
    return path,epoch==cfg['epochs']


def evaluation_commands(args,cfg,output):
    commands=test_helpers.evaluation_commands(args,cfg,output)
    for argv in commands:
        argv[3]='experiments.multiscale_tksa.evaluate'
        argv.extend(['--denoise-sigmas','25'])
    return commands


def main():
    args=parser().parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs<1 or not 1<=args.sparse_updates<=args.epochs*384:
        raise ValueError('Invalid tag/budget')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.backbone_lr,args.new_module_lr)):raise ValueError('Invalid LR')
    if args.preflight_only and args.phase!='train':raise ValueError('Preflight applies only to training')
    output=ROOT/'experiment_results/multiscale_tksa'/args.tag
    if args.phase=='report':
        rows=[json.loads(p.read_text()) for p in sorted((output/args.arm).glob('validation-*.json'))]
        print(json.dumps(rows,indent=2));return
    if args.phase=='evaluate':
        test_helpers.best_checkpoint(dict(arm=args.arm,run_name=f'{args.tag}-{args.arm}-{args.epochs}-seed20261013'))
    cfg=configuration(args);path=Path(cfg['report_directory'])/'configuration.json'
    directory=ROOT/'experiment_checkpoints'/cfg['run_name']
    def work():
        if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Signed recipe changed; use a new tag')
        if args.phase=='evaluate':
            if not path.is_file() or json.loads(path.read_text())!=cfg:raise RuntimeError('Missing training configuration')
            for argv in evaluation_commands(args,cfg,output):
                print(shlex.join(argv),flush=True)
                if not args.dry_run:ensure_gpu_idle();subprocess.run(argv,cwd=ROOT,check=True)
            return
        resume,complete=checkpoint_status(cfg,directory)
        argv=command(cfg,path,resume)
        print(json.dumps(cfg,indent=2,ensure_ascii=False),flush=True);print(shlex.join(argv),flush=True)
        if args.dry_run:print('Dry run only; no writes or training.');return
        if complete:print('Training already complete.');return
        ensure_gpu_idle()
        from .preflight import run as preflight
        proof_path=output/(args.arm+'-preflight.json')
        proof=json.loads(proof_path.read_text()) if proof_path.exists() else {}
        if not proof.get('passed') or proof.get('study_fingerprint')!=cfg['study_fingerprint']:preflight(cfg,proof_path)
        if args.preflight_only:print('Preflight only; disposable steps, no formal training.');return
        atomic_json(path,cfg);subprocess.run(argv,cwd=ROOT,check=True)
    if args.dry_run:work();return
    output.mkdir(parents=True,exist_ok=True)
    with (output/(args.arm+'-queue.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);work()


if __name__=='__main__':main()
