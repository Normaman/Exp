"""Foreground resume; short no-update autotune on idle GPU before first use."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import torch
from experiments.deformable_band_reparam.run import ROOT,directories
from experiments.deformable_band_reparam.model import AdaIR,optimizer_groups
from experiments.cross_band_kernel.run import verify_recipe
from experiments.coherent_band_recovery.training import identity
from experiments.local_band_transfer_v2.run import check_gpu_idle
from experiments.afr_fre.foreground import terminal_command
from utils.evaluation_progress import atomic_json,file_digest
from .resume import inspect_checkpoint,runtime_descriptor


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--total-epochs',type=int,help='TOTAL limit including completed epochs, not additional epochs')
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--benchmark-only',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    return p


def main():
    args=parser().parse_args();os.chdir(ROOT)
    cfg=json.loads(args.config.read_text());verify_recipe(cfg)
    results,weights=directories(cfg);last=weights/'last.ckpt'
    saved=torch.load(last,map_location='cpu',weights_only=False,mmap=True)
    completed=inspect_checkpoint(cfg,saved)
    default_total=saved.get('deformable_band_reparam_fast',{}).get('total_epochs',cfg['epochs'])
    total=args.total_epochs if args.total_epochs is not None else default_total
    if total<=completed and not args.benchmark_only:
        raise ValueError(f'Already completed{completed}; pass --total-epochs with a larger TOTAL limit')
    if cfg['batch_size']*cfg['accumulate']!=8 or cfg['updates_per_epoch']!=cfg['samples_per_epoch']//8:
        raise RuntimeError('Unexpected batch/update budget')
    selection_path=results/'fast_runtime_selection.json'
    command=[sys.executable,'-u','-m','experiments.deformable_band_reparam_fast.resume',
        '--config',str(args.config.resolve()),'--selection',str(selection_path),'--total-epochs',str(total)]
    print(f'Completed{completed} epochs/{saved["global_step"]} updates. Resume at epoch{completed+1}; TOTAL limit{total}.',flush=True)
    print(f'UNCHANGED batch{cfg["batch_size"]} x accumulate{cfg["accumulate"]}; {cfg["samples_per_epoch"]} draws; '
        f'{cfg["updates_per_epoch"]} updates/epoch. Full AdamW and epoch sampler resume, constant LRs.',flush=True)
    print(shlex.join(command),flush=True)
    if args.dry_run:return
    if not args.benchmark_only and (not sys.stdin.isatty() or not sys.stdout.isatty()):
        raise RuntimeError('Run directly in terminal; no nohup/pipes/background formal training')
    with (ROOT/'.deformable_band_reparam.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);check_gpu_idle()
        # Do not benchmark while another run writes the rolling checkpoint.
        source_digest=file_digest(last)
        previous=saved.get('deformable_band_reparam_fast')
        if selection_path.exists():
            selection=json.loads(selection_path.read_text())
            if selection['runtime']!=runtime_descriptor(selection['selected']) or selection['base_recipe_sha256']!=identity(cfg):
                raise RuntimeError('Pinned fast runtime changed; refusing silent migration')
            if previous is not None and previous['runtime']!=selection['runtime']:
                raise RuntimeError('Selection does not match resumed fast checkpoint')
            print('Reusing pinned measured runtime: '+json.dumps(selection['selected']),flush=True)
        elif previous is not None:
            raise RuntimeError('Fast selection record missing; recover it before resuming')
        else:
            from .benchmark import choose_fastest
            torch.manual_seed(cfg['seed'])
            net=AdaIR(configuration='deformable_band_reparam_'+cfg['arm'])
            state={k.removeprefix('net.'):v for k,v in saved['state_dict'].items()}
            net.load_state_dict(state,strict=True)
            optimizer_groups(net,cfg['backbone_lr'],cfg['retained_lr'],cfg['new_lr'])
            del saved,state
            selection=choose_fastest(net,cfg,args.warmup,args.repeats)
            selection.update(base_recipe_sha256=identity(cfg),benchmark_checkpoint_sha256=source_digest,
                starting_completed_epoch=completed,runtime=runtime_descriptor(selection['selected']))
            atomic_json(selection_path,selection)
            del net
        if file_digest(last)!=source_digest:raise RuntimeError('Checkpoint changed during preparation; retry after stopping old run')
        print('Selected runtime: '+json.dumps(selection['selected'])+
            '; measured SYNTHETIC compute speedup='+str(selection['estimated_compute_speedup']),flush=True)
        if args.benchmark_only:
            print('Benchmark only: NO optimizer steps/formal training started.',flush=True);return
        try:subprocess.run(terminal_command(command,results/'console.log'),cwd=ROOT,check=True)
        except subprocess.CalledProcessError as e:raise SystemExit(e.returncode) from None
        except KeyboardInterrupt:raise SystemExit(130) from None


if __name__=='__main__':main()
