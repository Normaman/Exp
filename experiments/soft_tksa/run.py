"""Offline soft-band + TKSA joint training. Default: 20 new constant-peak epochs.

--arm control is an optional matched hard-band TKSA continuation; not run by
default. Both migrate the same donor weights and existing AdamW moments.
"""

import argparse
import csv
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys

import torch

from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .runtime import ROOT,VARIANTS,source_digest,training_data_digest

DEFAULT_SOURCE=ROOT/'experiment_checkpoints/sparse-attention-recovery-v1-b2-tksa-5-seed20261013/best-macro-016--1000.2056.ckpt'


def inspect_source(path):
    p=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    hp=p['hyper_parameters']
    if hp['model_variant']!='cart_ablation_sparse_attention_tksa':raise ValueError('Need trained original-band TKSA')
    if hp['cart_backbone_scope']!='decoder_latent' or hp['cart_train_scope']!='frequency':
        raise ValueError('Source must have the same decoder+latent+frequency trainability')
    epoch=p['epoch']+1
    if p['global_step']!=epoch*384 or float(p['state_dict']['net.decoder_level1.2.attn.sparse_progress'])!=1.:
        raise ValueError('Source must be a complete epoch with full sparse attention')
    if p.get('sparse_attention_optimizer_steps')!=dict(attempted=epoch*384,successful=epoch*384):
        raise ValueError('Unexpected source optimizer counters')
    if len(p['optimizer_states'])!=1:raise ValueError('Expected one AdamW source state')
    return epoch,hp


def configuration(args):
    epoch,hp=inspect_source(args.source)
    from experiments.sparse_attention.runtime import source_digest as parent_digest
    digest=training_data_digest()
    if hp['source_sha256']!=parent_digest() or hp['training_data_sha256']!=digest:
        raise RuntimeError('Donor source/data fingerprint changed')
    official=Path(hp['reference_backbone']).resolve()
    if file_digest(official)!=hp['official_sha256']:raise RuntimeError('Official reference changed')
    output=ROOT/'experiment_results/soft_tksa'/args.tag/args.arm
    donor_validation=None
    for path in sorted((ROOT/'experiment_logs'/args.source.parent.name).glob('version_*/metrics.csv')):
        for row in csv.DictReader(path.open()):
            if row.get('epoch')==str(epoch-1) and row.get('val_score'):
                donor_validation={k.removeprefix('val_delta_psnr_'):float(v) for k,v in row.items()
                    if k.startswith('val_delta_psnr_') and v}
    cfg=dict(version=1,arm=args.arm,epochs=args.epochs,source_epoch=epoch,
        donor_validation_deltas=donor_validation,
        source_checkpoint=str(args.source.resolve()),source_checkpoint_sha256=file_digest(args.source),
        official_checkpoint=str(official),official_sha256=hp['official_sha256'],
        source_sha256=source_digest(),training_data_sha256=digest,
        report_directory=str(output),seed=20261013,patch_size=192,batch_size=2,accumulation=4,
        samples_per_epoch=3072,updates_per_epoch=384,sampling_strategy='original_profile',
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,
        lr_schedule='constant_peak_from_step_zero',warmup=0,
        backbone_scope='decoder_latent',frequency_scope='frequency',loss='final_L1_only',
        optimizer='AdamW; validated common moments preserved; new cutoff moments fresh',
        frequency='learnable soft ellipse fre1/fre2/fre3' if args.arm=='soft' else 'original hard bands',
        sparse_attention='trained decoder_level1.2.attn; full progress preserved')
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def command(cfg,config_path,run_name,resume=None):
    argv=[sys.executable,'-m','experiments.soft_tksa.train','--joint-config',str(config_path),
        '--model-variant',VARIANTS[cfg['arm']],'--run-name',run_name,
        '--reference-backbone',cfg['official_checkpoint'],'--seed','20261013',
        '--epochs',str(cfg['epochs']),'--samples-per-epoch','3072','--sampling-strategy','original_profile',
        '--patch-size','192','--batch-size','2','--accumulate-grad-batches','4','--num-workers','2',
        '--precision','bf16-mixed','--deterministic','warn','--warmup-epochs','0','--warmup-start-lr','0',
        '--lr',str(cfg['lr']),'--cart-backbone-lr',str(cfg['backbone_lr']),
        '--new-module-lr',str(cfg['new_module_lr']),'--cart-backbone-scope','decoder_latent',
        '--cart-train-scope','frequency','--cart-task-weight','0','--cart-balance-weight','0',
        '--validation-fraction','0.1','--validation-batch-size','1',
        '--validation-regression-penalty','2','--checkpoint-policy','compact']
    return argv+(['--resume',str(resume)] if resume else ['--init-backbone',cfg['source_checkpoint']])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--tag',default='soft-tksa-v1-b2')
    parser.add_argument('--arm',choices=tuple(VARIANTS),default='soft')
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.epochs<1 or not args.tag or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in args.tag):
        raise ValueError('Invalid tag/budget')
    cfg=configuration(args)
    output=Path(cfg['report_directory']);path=output/'configuration.json'
    run_name=f'{args.tag}-{args.arm}-{args.epochs}-seed20261013'
    directory=ROOT/'experiment_checkpoints'/run_name
    def work():
        if path.exists() and json.loads(path.read_text())!=cfg:
            raise RuntimeError('Existing experiment configuration changed; use its original command')
        resume=directory/'last.ckpt'
        if resume.exists():
            cp=torch.load(resume,map_location='cpu',weights_only=False,mmap=True)
            hp=cp['hyper_parameters']
            if hp.get('joint_configuration')!=cfg:raise RuntimeError('Resume provenance mismatch')
            if cp['global_step']!=(cp['epoch']+1)*384:raise RuntimeError('Cannot resume partial epoch')
            if cp['epoch']+1>=args.epochs:
                print('Training budget already complete. No training started.');return
        elif directory.exists():
            raise RuntimeError('Checkpoint directory exists without last.ckpt; inspect before restarting')
        else:resume=None
        argv=command(cfg,path,run_name,resume)
        print(json.dumps(cfg,indent=2,ensure_ascii=False),flush=True)
        print(shlex.join(argv),flush=True)
        if args.dry_run:
            print('Dry run only: no files written, no training started.');return
        ensure_gpu_idle()
        atomic_json(path,cfg)
        subprocess.run(argv,cwd=ROOT,check=True)
    if args.dry_run:work()
    else:
        output.mkdir(parents=True,exist_ok=True)
        with (output/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            work()


if __name__=='__main__':main()
