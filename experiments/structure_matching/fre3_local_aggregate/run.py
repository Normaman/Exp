"""Serial, provenance-pinned comparison of control/conv/aggregate arms."""
import argparse
import fcntl
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

import torch
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .model import ARMS
from .runtime import ROOT,VARIANTS,source_digest,training_data_digest


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='fre3-local-aggregate-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['control','conv','aggregate'])
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--phase',choices=('train','evaluate','all'),default='train')
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--lr',type=float,default=5e-6)
    p.add_argument('--backbone-lr',type=float,default=2e-6)
    p.add_argument('--new-module-lr',type=float,default=5e-5)
    p.add_argument('--official',type=Path,default=ROOT/'ckpt/adair5d.ckpt')
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--tasks',nargs='+',default=['enhance','denoise','derain','dehaze','deblur'],
        choices=('enhance','denoise','derain','dehaze','deblur'))
    p.add_argument('--dry-run',action='store_true')
    return p


def configuration(args,arm,code_sha,data_sha,official_sha):
    run=f'{args.tag}-{arm}-{args.epochs}-seed20261013'
    cfg=dict(version=1,arm=arm,epochs=args.epochs,run_name=run,
        official=str(args.official.resolve()),official_sha256=official_sha,
        source_sha256=code_sha,training_data_sha256=data_sha,precision=args.precision,
        lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        report_directory=str(ROOT/'experiment_results/fre3_local_aggregate'/args.tag/arm),
        recipe='original_profile; 3072 samples/epoch; patch192; batch2/accumulate4; seed20261013; val0.1',
        schedule='constant peak learning rates; no warmup or decay',
        selection='five-family mean PSNR gain; average denoise sigmas first; no task gates',
        backbone='official AdaIR; decoder+latent+frequency trainable; encoder frozen',
        loss='final L1 only',
        mechanism=('original FreRefine' if arm=='control' else
            'original global gate plus local conv residual' if arm=='conv' else
            'Fre3 low-conditioned spatial gate plus local QK/V aggregation replacing global-only interaction'),
        test_policy='validation is for selection; held-out test only after training')
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def train_command(cfg,config_path,resume=None):
    cmd=[sys.executable,'-u','-m','experiments.structure_matching.fre3_local_aggregate.train',
        '--study-config',str(config_path),'--model-variant',VARIANTS[cfg['arm']],
        '--run-name',cfg['run_name'],'--reference-backbone',cfg['official'],
        '--epochs',str(cfg['epochs']),'--seed','20261013','--samples-per-epoch','3072',
        '--sampling-strategy','original_profile','--patch-size','192','--batch-size','2',
        '--accumulate-grad-batches','4','--num-workers','2','--precision',cfg['precision'],
        '--deterministic','warn','--warmup-epochs','0','--warmup-start-lr','0',
        '--lr',str(cfg['lr']),'--cart-backbone-lr',str(cfg['backbone_lr']),
        '--new-module-lr',str(cfg['new_module_lr']),'--cart-backbone-scope','decoder_latent',
        '--cart-train-scope','frequency','--cart-task-weight','0','--cart-balance-weight','0',
        '--validation-fraction','.1','--validation-batch-size','1',
        '--validation-regression-penalty','0','--checkpoint-policy','compact']
    return cmd+(['--resume',str(resume)] if resume else ['--init-backbone',cfg['official']])


def checkpoint_status(cfg,directory):
    last=directory/'last.ckpt';done=directory/'training_complete.json'
    if not last.exists():
        if done.exists() or (directory.exists() and any(directory.glob('*.ckpt'))):
            raise RuntimeError(f'Partial checkpoint directory without last.ckpt: {directory}')
        return None,False
    cp=torch.load(last,map_location='cpu',weights_only=False,mmap=True)
    if cp['hyper_parameters'].get('study_configuration')!=cfg:
        raise RuntimeError('Resume config differs; use another --tag for a new recipe')
    epoch=cp['epoch']+1;step=epoch*384
    if cp['global_step']!=step or cp['context_spatial_optimizer_steps']!=dict(attempted=step,successful=step):
        raise RuntimeError('Resume requires a completed epoch with finite optimizer updates')
    if not 1<=epoch<=cfg['epochs']:raise RuntimeError('Invalid completed epoch count')
    complete=epoch==cfg['epochs']
    if done.exists():
        record=json.loads(done.read_text())
        if not complete or record['completed_epochs']!=cfg['epochs']:
            raise RuntimeError('Completion marker disagrees with checkpoint')
    return last,complete


def main():
    args=parser().parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag) or args.epochs<1:raise ValueError('Invalid tag/epochs')
    if len(set(args.arms))!=len(args.arms):raise ValueError('Duplicate arms')
    for v in (args.lr,args.backbone_lr,args.new_module_lr):
        if not math.isfinite(v) or v<=0:raise ValueError('Learning rates must be finite and positive')
    output=ROOT/'experiment_results/fre3_local_aggregate'/args.tag
    code,data,official=source_digest(),training_data_digest(),file_digest(args.official)
    if args.phase=='evaluate' and not args.dry_run:
        missing=[]
        for arm in args.arms:
            d=ROOT/'experiment_checkpoints'/f'{args.tag}-{arm}-{args.epochs}-seed20261013'
            if not list(d.glob('best-balanced-*.ckpt')):missing.append(f'{arm}: {d}')
        if missing:raise RuntimeError('Missing best-balanced checkpoint(s):\n'+'\n'.join(missing))

    def execute():
        for arm in args.arms:
            cfg=configuration(args,arm,code,data,official)
            config_path=Path(cfg['report_directory'])/'configuration.json'
            directory=ROOT/'experiment_checkpoints'/cfg['run_name']
            if config_path.exists() and json.loads(config_path.read_text())!=cfg:
                raise RuntimeError(f'Changed config {config_path}; use a new tag')
            resume,complete=checkpoint_status(cfg,directory)
            if args.phase in ('train','all'):
                command=train_command(cfg,config_path,resume)
                print(shlex.join(command),flush=True)
                if not args.dry_run and not complete:
                    if not resume and (ROOT/'experiment_logs'/cfg['run_name']).exists() and not config_path.exists():
                        raise RuntimeError('Logs exist without a checkpoint; inspect failed initialization')
                    atomic_json(config_path,cfg);ensure_gpu_idle()
                    subprocess.run(command,cwd=ROOT,check=True)
            if args.phase in ('evaluate','all'):
                best=sorted(directory.glob('best-balanced-*.ckpt'))
                if len(best)!=1:
                    if not args.dry_run:raise RuntimeError(f'Expected one balanced best in {directory}')
                    checkpoint=directory/'best-balanced-<epoch>-<score>.ckpt'
                else:checkpoint=best[0]
                command=[sys.executable,'-u','-m','experiments.structure_matching.fre3_local_aggregate.evaluate',
                    '--ckpt',str(checkpoint),'--data-root',str(args.data_root.resolve()),
                    '--output-root',str(output/'evaluations'),'--result-name',arm+'-full',
                    '--tasks',*args.tasks,'--seed','0','--max-images','0','--save-images',
                    '--resume-evaluation','--tile-size','256','--tile-overlap','32',
                    '--tile-tasks','deblur','--tile-batch-size','1']
                print(shlex.join(command),flush=True)
                if not args.dry_run:ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)
    if args.dry_run:
        execute();print('Dry run only: no training, inference, logs or checkpoints created.');return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute()


if __name__=='__main__':main()
