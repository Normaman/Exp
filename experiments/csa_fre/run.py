"""User-started foreground queue; fixes effective batch8 and preserves old runs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

from experiments.cross_band_kernel import run as common
from experiments.lifting_recovery.run import default_source
from experiments.afr_fre.foreground import terminal_command
from utils.evaluation_progress import atomic_json, file_digest
from .operators import ARMS

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', default='csa-fre-v1')
    p.add_argument('--arms', nargs='+', choices=ARMS, default=['decomposed'])
    for name in ('init-ckpt','train-root','lists-root'):
        p.add_argument('--'+name, type=Path)
    for name, value in (('epochs',30),('samples-per-epoch',3072),('patch-size',192),
                        ('batch-size',2),('accumulate-grad-batches',4),('num-workers',2),
                        ('seed',20261013),('fit-updates',512),('fit-eval-interval',128)):
        p.add_argument('--'+name,type=int,default=value)
    for name,value in (('backbone-lr',5e-6),('retained-lr',1e-5),('new-module-lr',5e-5),('fit-lr',2e-4)):
        p.add_argument('--'+name,type=float,default=value)
    p.add_argument('--precision',choices=('bf16-mixed','32-true'),default='bf16-mixed')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    return p


def recipe(args,arm):
    if not args.arms or len(set(args.arms)) != len(args.arms) or arm not in args.arms:
        raise ValueError('Distinct selected arms required')
    if args.batch_size * args.accumulate_grad_batches != 8:
        raise ValueError('This study fixes effective batch8; use microbatch8/accumulate1 or2/4, not batch32')
    try:
        server = Path('/root/autodl-tmp/data_reduced/Train').is_dir()
    except PermissionError:
        server = False
    train = args.train_root or (Path('/root/autodl-tmp/data_reduced/Train') if server else ROOT/'data_reduced/Train')
    values = dict(vars(args), arm='full', init_ckpt=args.init_ckpt or default_source(),
                  train_root=train, lists_root=args.lists_root or train.parent/'lists')
    cfg = common.recipe(SimpleNamespace(**values))
    dependencies = ('experiments/cross_band_kernel/train.py','experiments/afr_fre/train.py',
                    'experiments/fmr_fre_v2/structure_metrics.py','experiments/fmr_fre_v2/audit.py',
                    'experiments/joint_band_recovery/model.py')
    cfg.update(study='csa_fre',arm=arm,loss='final RGB L1 only',
        initialization='shared bounded teacher-forced LINEAR fusion fit; attention readout remains zero; fresh optimizer',
        comparison='window vs decomposed: same tensors, common prepared weights, same initial outputs/effective batch/updates',
        window=4,heads=4,attention_widths=[64,64,48],
        fit_selection='minimum normalized interaction feature L1 on fixed training-side holdout probes; NOT test-set selection',
        paper='Efficient Concertormer for Image Deblurring and Beyond, ICCV2025; CSA-inspired adaptation, NOT reproduction',
        paper_url='https://setsunil.github.io/CSA/',
        intervention_crops_per_task=10,
        updates_per_epoch=cfg['samples_per_epoch']//8,total_updates=cfg['epochs']*cfg['samples_per_epoch']//8,
        code_sha256={**cfg['code_sha256'],**{n:file_digest(ROOT/n) for n in dependencies},
            **{str(p.relative_to(ROOT)):file_digest(p) for p in (ROOT/'experiments/csa_fre').glob('*.py')}})
    return cfg


def directories(cfg):
    return (ROOT/'experiment_results/csa_fre'/cfg['tag']/cfg['arm'],
            ROOT/'experiment_checkpoints'/(cfg['tag']+'-'+cfg['arm']))


def check_job(cfg,resume):
    results,weights = directories(cfg)
    path = results/'configuration.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError('Changed recipe; choose a new tag')
    if not path.exists() and ((results.exists() and any(results.iterdir())) or
                              (weights.exists() and any(weights.iterdir()))):
        raise RuntimeError('Unrecognized existing results; refusing overwrite')
    if resume and (not path.exists() or not (weights/'last.ckpt').exists()):
        raise RuntimeError('No matching completed-epoch native checkpoint')
    if not resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError('Existing weights; use exact-recipe --resume')
    return path


def main():
    args = parser().parse_args()
    if args.resume and args.prepare_only:
        raise ValueError('Preparation-only cannot resume formal training')
    os.chdir(ROOT)
    jobs = []
    for arm in args.arms:
        cfg = recipe(args,arm)
        path = check_job(cfg,args.resume)
        command = [sys.executable,'-u','-m','experiments.csa_fre.train','--config',str(path)]
        if args.resume:
            command.append('--resume')
        if args.prepare_only:
            command.append('--prepare-only')
        jobs.append((cfg,path,command))
        print(shlex.join(command),flush=True)
    cfg = jobs[0][0]
    print(f"Selected {args.arms}; {cfg['epochs']} epochs EACH. Three FreRefine bodies replaced.\n"
          'Soft FFT/front guide CA/tail CA/AFEM/Star/TKSA/para scales preserved. No old FreRefine gates.\n'
          f"Shared base-only calibration <= {cfg['fit_updates']} updates, NOT formal training/method gain.\n"
          f"patch{cfg['patch_size']}; microbatch{cfg['batch_size']} x accumulate{cfg['accumulate']}; "
          f"{cfg['updates_per_epoch']} updates/epoch, {cfg['total_updates']} total updates PER ARM.\n"
          'Five equally sampled task families, noise25 only, reduced train, same370 grouped validation crops.\n'
          f"All ACTIVE backbone unfrozen; constant LRs {cfg['backbone_lr']:g}/{cfg['retained_lr']:g}/{cfg['new_lr']:g}; "
          'L1 only, no automatic LR reduction/early stop. TQDM terminal progress + console.log.',flush=True)
    if args.dry_run:
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError('Run in a terminal, without nohup/pipe/redirection')
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (ROOT/'.csa_fre.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cfg,path,command in jobs:
            check_gpu_idle()
            check_job(cfg,args.resume)
            if not path.exists():
                atomic_json(path,cfg)
            try:
                subprocess.run(terminal_command(command,path.parent/'console.log'),cwd=ROOT,check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None


if __name__ == '__main__':
    main()
