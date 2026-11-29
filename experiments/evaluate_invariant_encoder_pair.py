"""Evaluate best and last independently without changing signed training sources."""
import argparse
import fcntl
from pathlib import Path
import re
import shlex
import subprocess
import sys
import torch
from experiments.invariant_encoder.runtime import ROOT, source_digest
from experiments.official_msfn.run import ensure_gpu_idle


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='invariant-encoder-v1')
    p.add_argument('--arm',choices=('control','paired','match','aligned'),default='match')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--which',nargs='+',choices=('best','last'),default=['best','last'])
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--dry-run',action='store_true')
    return p


def selected_checkpoints(args):
    directory=ROOT/'experiment_checkpoints'/f'{args.tag}-{args.arm}-{args.epochs}-seed20261013'
    selected=[]
    for label in args.which:
        paths=list(directory.glob('best-balanced-*.ckpt')) if label=='best' else [directory/'last.ckpt']
        if len(paths)!=1 or not paths[0].is_file():
            raise RuntimeError(f'Expected one {label} checkpoint in {directory}')
        selected.append((label,paths[0]))
    return selected


def main():
    args=parser().parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs<1 or len(set(args.which))!=len(args.which):
        raise ValueError('Invalid tag, epochs or duplicate checkpoint selection')
    output=ROOT/'experiment_results/invariant_encoder'/args.tag/'evaluations'
    digest=source_digest();commands=[]
    # Check both checkpoints before committing GPU time to the first one.
    for label,path in selected_checkpoints(args):
        cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        hp=cp['hyper_parameters'];state=cp['state_dict'];epoch=cp['epoch']+1
        if (hp.get('model_variant')!='cart_ablation_invariant_encoder_'+args.arm
                or hp.get('invariant_encoder_version')!=1
                or hp.get('study_configuration',{}).get('source_sha256')!=digest):
            raise RuntimeError(f'Wrong model/source version: {path}')
        if (float(state.get('net._encoder_progress',-1))!=1.
                or float(state.get('net._fusion_progress',-1))!=1.):
            raise RuntimeError(f'Checkpoint has not fully migrated: {path}')
        step=epoch*384
        if (not 1<=epoch<=args.epochs or cp.get('global_step')!=step
                or cp.get('context_spatial_optimizer_steps')!=dict(attempted=step,successful=step)):
            raise RuntimeError(f'Expected a complete finite-update epoch: {path}')
        print(f'{label}: completed epoch {epoch}, {path.name}',flush=True)
        commands.append([sys.executable,'-u','-m','experiments.invariant_encoder.evaluate',
            '--ckpt',str(path),'--data-root',str(args.data_root.resolve()),'--output-root',str(output),
            '--result-name',f'{args.arm}-{label}-full-test',
            '--tasks','enhance','denoise','derain','dehaze','deblur',
            '--denoise-sigmas','25','--seed','0','--max-images','0',
            '--save-images','--resume-evaluation','--tile-size','256','--tile-overlap','32',
            '--tile-tasks','deblur','--tile-batch-size','1'])
        del cp,state
    for command in commands:print(shlex.join(command),flush=True)
    if args.dry_run:
        print('Dry run only: no evaluation or output files.');return
    ensure_gpu_idle()
    output.mkdir(parents=True,exist_ok=True)
    with (output/'best-last.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for command in commands:
            ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
