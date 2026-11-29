"""Evaluate the continued global best using the unchanged native model."""
import argparse
import shlex
import subprocess
import sys

from experiments.official_msfn.run import ensure_gpu_idle
from .run import DIRECTORY,OUTPUT,ROOT


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--ckpt');p.add_argument('--dry-run',action='store_true')
    args,remaining=p.parse_known_args()
    if args.ckpt:checkpoint=args.ckpt
    else:
        best=list(DIRECTORY.glob('best-balanced-*.ckpt'))
        if len(best)!=1:raise SystemExit('No unique continued best; prepare/run the fast continuation first.')
        checkpoint=str(best[0])
    command=[sys.executable,'-u','-m','experiments.reference_recovery.evaluate','--ckpt',checkpoint,*remaining]
    defaults={'--output-root':[str(OUTPUT/'evaluations')],'--result-name':['contribution-fast-full'],
              '--seed':['0'],'--max-images':['0'],'--tile-size':['256'],'--tile-overlap':['32'],
              '--tile-tasks':['deblur'],'--tile-batch-size':['1'],'--save-images':[],'--resume-evaluation':[]}
    for flag,values in defaults.items():
        if flag not in remaining:command.extend([flag,*values])
    print(shlex.join(command),flush=True)
    if args.dry_run:print('Dry run only; no inference.');return
    ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
