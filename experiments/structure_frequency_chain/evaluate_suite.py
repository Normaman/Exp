"""Validation-best/last evaluation of all requested replacement arms."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import file_digest
from .model import ARMS, AUDITS
from .runtime import ROOT, check, native_checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='structure-frequency-chain-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--which',nargs='+',choices=('best','last'),default=['best','last'])
    p.add_argument('--intervention',choices=AUDITS,default='native')
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    for arm in args.arms:
        folder=ROOT/'experiment_results/structure_frequency_chain'/args.tag/arm
        cfg=json.loads((folder/'configuration.json').read_text());check(cfg,training=False)
        directory=ROOT/'experiment_checkpoints'/cfg['run_name']
        for which in args.which:
            paths=list(directory.glob('best-balanced-*.ckpt')) if which=='best' else [directory/'last.ckpt']
            if len(paths)!=1 or not paths[0].is_file():raise RuntimeError(f'Missing/ambiguous {which}: {directory}')
            checkpoint=paths[0];native_checkpoint(checkpoint,cfg)
            name=f'{which}-{checkpoint.stem}-{file_digest(checkpoint)[:10]}-{args.intervention}-full'
            command=[sys.executable,'-u','-m','experiments.structure_frequency_chain.evaluate','--ckpt',str(checkpoint),
                '--data-root',str(args.data_root.resolve()),'--output-root',str(folder/'evaluations'),'--result-name',name,
                '--intervention',args.intervention,'--tasks','enhance','denoise','derain','dehaze','deblur',
                '--denoise-sigmas','25','--seed','0','--save-images','--resume-evaluation',
                '--tile-size','256','--tile-overlap','32','--tile-tasks','deblur']
            print(shlex.join(command),flush=True)
            if not args.dry_run:
                ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
