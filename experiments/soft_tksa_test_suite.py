"""Offline native soft-TKSA test: full standard sets, random100 or full GoPro."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from evaluate_experiment import build_parser, summarize_rows, write_csv, image_paths, find_target
from experiments.frequency_validation_suite.evaluate_selected import prepare_gopro_data
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.soft_tksa.runtime import register, source_digest
from utils.evaluation_progress import atomic_json, evaluation_protocol, load_progress

ROOT = Path(__file__).resolve().parents[1]
VARIANT = 'cart_ablation_soft_tksa_soft'
FIELDS = ['dataset','input','target','restored','psnr','ssim']
STANDARD = ['enhance','denoise','derain','dehaze']


def arguments(args, tasks, root, name):
    return ['--ckpt',str(args.ckpt),'--data-root',str(root),
            '--output-root',str(args.output/'evaluations'),'--result-name',name,
            '--tasks',*tasks,'--seed','0','--max-images','0','--save-images',
            '--resume-evaluation','--tile-size','256','--tile-overlap','32',
            '--tile-tasks','deblur','--tile-batch-size','1']


def protocol(argv):
    value=evaluation_protocol(build_parser().parse_args(argv),VARIANT)
    value['soft_tksa_source_sha256']=source_digest()
    return value


def gopro_scope(args):
    if args.gopro_full:
        files=image_paths(args.data_root/'deblur/gopro/input')
        if not files:
            raise RuntimeError('GoPro input directory is empty')
        for path in files:
            find_target('deblur',path,args.data_root/'deblur/gopro/target')
        return args.data_root,'gopro-full',len(files)
    return args.output/'sample_data','gopro-random100-seed20261020',100


def migrate_saved_standard(source, destination, full_protocol, target_protocol):
    """Validate original provenance, copy only unchanged non-GoPro results."""
    if (destination/'evaluation_manifest.json').exists() or not source.is_dir():
        return 0
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError('Incomplete migration: preserve it and choose a new output')
    if set(target_protocol['tasks']) != set(STANDARD):
        raise RuntimeError('Only standard-task scope migration is supported')
    for key in set(full_protocol)|set(target_protocol):
        if key not in {'tasks','inventory_sha256'} and full_protocol.get(key)!=target_protocol.get(key):
            raise RuntimeError(f'Migration protocol differs: {key}')
    rows,_=load_progress(source,full_protocol)
    rows=[dict(r) for r in rows if r['dataset']!='deblur_gopro']
    for row in rows:
        original=Path(row['restored'])
        saved=destination/'restored_images'/row['dataset']/original.name
        saved.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(original,saved)
        row['restored']=str(saved)
    if rows:
        write_csv(destination/'per_image_metrics.csv',rows,FIELDS)
        write_csv(destination/'summary_metrics.csv',summarize_rows(rows),
                  ['dataset','num_images','psnr','ssim'])
    atomic_json(destination/'evaluation_manifest.json',target_protocol)
    atomic_json(destination/'migration.json',dict(source=str(source),copied_images=len(rows),
        note='Unchanged checkpoint/data/precision; only task scope narrowed. Original files preserved.'))
    return len(rows)


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt',type=Path,default=ROOT/'experiment_checkpoints/soft-tksa-v1-b2-soft-20-seed20261013/last.ckpt')
    parser.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    parser.add_argument('--output',type=Path,default=ROOT/'experiment_results/soft_tksa_test_20261025')
    parser.add_argument('--import-progress',type=Path,default=ROOT/'experiment_results/soft_tksa_full_20261025/cart_ablation_soft_tksa_soft/epoch20-native-full')
    parser.add_argument('--no-import',action='store_true',help='Use for a different checkpoint; choose a new --output too.')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--gopro-full',action='store_true',help='Evaluate every local GoPro test pair instead of random100.')
    args=parser.parse_args()
    args.ckpt,args.data_root,args.output=args.ckpt.resolve(),args.data_root.resolve(),args.output.resolve()
    register()
    standard=arguments(args,STANDARD,args.data_root,'standard-full')
    gopro_root,gopro_name,gopro_count=gopro_scope(args)
    gopro=arguments(args,['deblur'],gopro_root,gopro_name)
    commands=[[sys.executable,'-u','-m','experiments.soft_tksa.evaluate',*a] for a in [standard,gopro]]
    for command in commands:print(shlex.join(command),flush=True)
    if args.dry_run:
        print(f'Dry run: no inference, files or symlinks created. GoPro: {gopro_name}, {gopro_count} images.')
        return
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ensure_gpu_idle()
        if not args.gopro_full:
            args.gopro_samples,args.sample_seed=100,20261020
            prepare_gopro_data(args)
        # A completion marker from a different scope must not describe this run.
        (args.output/'suite_complete.json').unlink(missing_ok=True)
        destinations=[args.output/'evaluations'/VARIANT/name for name in
                      ['standard-full',gopro_name]]
        if not args.no_import:
            full=arguments(args,[*STANDARD,'deblur'],args.data_root,'unused')
            count=migrate_saved_standard(args.import_progress,destinations[0],protocol(full),protocol(standard))
            print(f'Imported {count} verified existing images/metrics; no repeated inference.',flush=True)
        env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        for command in commands:
            subprocess.run(command,check=True,cwd=ROOT,env=env)
        rows=[]
        for directory,argv in zip(destinations,[standard,gopro]):
            saved,_=load_progress(directory,protocol(argv));rows.extend(saved)
        expected={'enhance_lol':15,'denoise_bsd68_sigma15':68,'denoise_bsd68_sigma25':68,
                  'denoise_bsd68_sigma50':68,'derain_rain100l':100,'dehaze_sots':500,'deblur_gopro':gopro_count}
        summary=summarize_rows(rows)
        counts={r['dataset']:r['num_images'] for r in summary if r['dataset']!='macro_average'}
        if counts!=expected:raise RuntimeError(f'Unexpected test counts: {counts}')
        write_csv(args.output/'per_image_metrics.csv',rows,FIELDS)
        write_csv(args.output/'summary_metrics.csv',summary,['dataset','num_images','psnr','ssim'])
        atomic_json(args.output/'suite_complete.json',dict(num_images=len(rows),counts=counts,
            checkpoint=str(args.ckpt),gopro_scope=gopro_name,
            gopro_sample_seed=None if args.gopro_full else 20261020))
        print(json.dumps(summary,indent=2),flush=True)
        print(f'Results: {args.output}',flush=True)


if __name__=='__main__':
    main()
