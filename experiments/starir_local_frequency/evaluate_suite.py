"""Test validation-best and last; never select checkpoints by test scores."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from .runtime import ROOT,file_digest
from .model import ARMS
from .run import ensure_idle


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='starir-lf-v1')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['baseline','contribution'])
    p.add_argument('--which',nargs='+',choices=['best','last'],default=['best','last'])
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    p.add_argument('--max-images',type=int,default=0,help='0 is full data; nonzero first-N is SMOKE ONLY')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.max_images<0:raise ValueError('Nonnegative max-images')
    for arm in a.arms:
        root=ROOT/'experiment_results/starir_local_frequency'/a.tag/arm
        cfg=json.loads((root/'configuration.json').read_text())
        checkpoint_dir=Path(cfg['checkpoint_dir'])
        for which in a.which:
            paths=list(checkpoint_dir.glob('best-*.ckpt')) if which=='best' else [checkpoint_dir/'last.ckpt']
            if len(paths)!=1 or not paths[0].is_file():raise RuntimeError(f'Missing/unambiguous {which}: {checkpoint_dir}')
            checkpoint=paths[0]
            suffix='full' if not a.max_images else f'SMOKE-first{a.max_images}'
            result_name=f'{which}-{checkpoint.stem}-{file_digest(checkpoint)[:10]}-{suffix}'
            cmd=[sys.executable,'-u','-m','experiments.starir_local_frequency.evaluate','--ckpt',str(checkpoint),
                '--data-root',str(a.data_root.resolve()),'--output-root',str(root/'evaluations'),
                '--result-name',result_name,'--tasks','enhance','denoise','derain','dehaze','deblur',
                '--denoise-sigmas','25','--seed','0','--max-images',str(a.max_images),'--save-images',
                '--resume-evaluation','--tile-size','256','--tile-overlap','32','--tile-tasks','deblur']
            print(shlex.join(cmd),flush=True)
            if not a.dry_run:ensure_idle();subprocess.run(cmd,cwd=ROOT,check=True)


if __name__=='__main__':main()
