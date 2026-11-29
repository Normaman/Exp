"""Offline best-vs-final test runner, outside the training source fingerprint."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

import torch

from experiments.cross_scale_encoder.model import ARMS
from experiments.cross_scale_encoder.runtime import ROOT, VARIANTS, source_digest
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json, file_digest

TASKS = ('enhance','denoise','derain','dehaze','deblur')


def parser():
    result=argparse.ArgumentParser(description=__doc__)
    result.add_argument('--tag',default='cross-scale-encoder-v1')
    result.add_argument('--arm',choices=ARMS,default='cross')
    result.add_argument('--epochs',type=int,default=40)
    result.add_argument('--which',nargs='+',choices=('best','last'),default=['best','last'])
    result.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS))
    result.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test'))
    result.add_argument('--output-root',type=Path)
    result.add_argument('--allow-incomplete-last',action='store_true',
                        help='Explicitly test the latest completed epoch before final training; labelled latest, never final')
    result.add_argument('--report-only',action='store_true')
    result.add_argument('--dry-run',action='store_true')
    return result


def select_snapshots(args):
    run_name=f'{args.tag}-{args.arm}-{args.epochs}-seed20261013'
    directory=ROOT/'experiment_checkpoints'/run_name
    code=source_digest()
    records=[]
    for role in args.which:
        if role=='best':
            paths=list(directory.glob('best-balanced-*.ckpt'))
            if len(paths)!=1:
                raise ValueError(f'需要唯一验证最优权重，当前找到{len(paths)}个：{directory}')
            path=paths[0]
        else:
            path=directory/'last.ckpt'
            if not path.is_file():raise ValueError(f'尚未找到最后轮权重：{path}')
        checkpoint=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        hp=checkpoint.get('hyper_parameters',{});cfg=hp.get('study_configuration',{})
        if (hp.get('cross_scale_encoder_version')!=1 or cfg.get('source_sha256')!=code
                or cfg.get('arm')!=args.arm or cfg.get('run_name')!=run_name
                or hp.get('model_variant')!=VARIANTS[args.arm] or cfg.get('epochs')!=args.epochs):
            raise ValueError(f'权重的实验身份、训练配置或源码与当前入口不一致：{path}')
        epoch=checkpoint['epoch']+1;step=epoch*384
        if (not 1<=epoch<=args.epochs or checkpoint.get('global_step')!=step
                or checkpoint.get('context_spatial_optimizer_steps')!=dict(attempted=step,successful=step)):
            raise ValueError(f'需要完整轮次且更新计数一致的权重：{path}')
        label=role
        if role=='last' and epoch!=args.epochs:
            if not args.allow_incomplete_last:
                raise ValueError(f'last.ckpt目前仅完成第{epoch}/{args.epochs}轮，不是最后一轮。'
                                 '请等该组训练结束；若只测最优轮，添加 --which best。'
                                 '仅需临时测当前轮时，可显式添加 --allow-incomplete-last。尚未启动测试。')
            label='latest'
        del checkpoint
        records.append(dict(role=role,label=label,epoch=epoch,checkpoint=str(path.resolve()),
                            checkpoint_sha256=file_digest(path)))
    return records


def command(args,record,output):
    tasks=[task for task in TASKS if task in args.tasks]
    scope='full' if tasks==list(TASKS) else '-'.join(tasks)
    name=f'{args.arm}-{record["label"]}-epoch{record["epoch"]:03d}-{scope}'
    return [sys.executable,'-u','-m','experiments.cross_scale_encoder.evaluate',
        '--ckpt',record['checkpoint'],'--data-root',str(args.data_root.resolve()),
        '--output-root',str(output),'--result-name',name,'--tasks',*tasks,
        '--seed','0','--max-images','0','--save-images','--resume-evaluation',
        '--tile-size','256','--tile-overlap','32','--tile-tasks','deblur','--tile-batch-size','1']


def report(args,records,output):
    from evaluate_experiment import write_csv
    results={};flat=[]
    for record in records:
        argv=command(args,record,output)
        name=argv[argv.index('--result-name')+1]
        path=output/VARIANTS[args.arm]/name/'summary_metrics.csv'
        rows=list(csv.DictReader(path.open())) if path.exists() else []
        results[record['role']]={r['dataset']:r for r in rows if r['dataset']!='macro_average'}
        flat.extend(dict(role=record['label'],epoch=record['epoch'],**r) for r in rows if r['dataset']!='macro_average')
    scope='full' if set(args.tasks)==set(TASKS) else '-'.join(t for t in TASKS if t in args.tasks)
    stem=f'{args.arm}-'+ '-'.join(r['label'] for r in records)+'-'+scope
    if flat:write_csv(output/(stem+'-metrics.csv'),flat,list(flat[0]))
    comparison=[]
    if set(results)=={'best','last'}:
        for dataset in sorted(set(results['best'])&set(results['last'])):
            best,last=results['best'][dataset],results['last'][dataset]
            if best['num_images']!=last['num_images']:continue
            comparison.append(dict(dataset=dataset,num_images=int(best['num_images']),
                best_epoch=next(r['epoch'] for r in records if r['role']=='best'),
                last_epoch=next(r['epoch'] for r in records if r['role']=='last'),
                best_psnr=float(best['psnr']),last_psnr=float(last['psnr']),
                delta_psnr=float(last['psnr'])-float(best['psnr']),
                best_ssim=float(best['ssim']),last_ssim=float(last['ssim']),
                delta_ssim=float(last['ssim'])-float(best['ssim'])))
        if comparison:write_csv(output/(stem+'-comparison.csv'),comparison,list(comparison[0]))
    print(json.dumps(dict(metrics=flat,comparison=comparison),ensure_ascii=False,indent=2),flush=True)


def main():
    args=parser().parse_args()
    if (not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag) or args.epochs<1
            or len(set(args.which))!=len(args.which) or len(set(args.tasks))!=len(args.tasks)):
        raise SystemExit('无效的tag、轮数或重复选项。')
    # Validate both checkpoints before any inference; never mistake epoch39 for final40.
    try:records=select_snapshots(args)
    except (ValueError,FileNotFoundError) as error:raise SystemExit(str(error)) from error
    output=(args.output_root or ROOT/'experiment_results/cross_scale_encoder'/args.tag/'snapshot_evaluations').resolve()
    for record in records:
        print(f'{record["label"]}: 第{record["epoch"]}轮，{record["checkpoint"]}',flush=True)
        if not args.report_only:print(shlex.join(command(args,record,output)),flush=True)
    if args.dry_run:
        print('Dry run only: no inference or writes.',flush=True);return
    if args.report_only:report(args,records,output);return
    ensure_gpu_idle()
    output.mkdir(parents=True,exist_ok=True)
    with (output/'snapshot-evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scope='full' if set(args.tasks)==set(TASKS) else '-'.join(t for t in TASKS if t in args.tasks)
        labels='-'.join(record['label'] for record in records)
        selection=output/f'{args.arm}-{labels}-{scope}-selection.json'
        atomic_json(selection,dict(arm=args.arm,tasks=[t for t in TASKS if t in args.tasks],snapshots=records,
                                   delta_definition='last minus best; positive means last better'))
        for record in records:
            ensure_gpu_idle()
            if file_digest(record['checkpoint'])!=record['checkpoint_sha256']:
                raise RuntimeError('权重在选择后发生变化，请等待训练结束再测试。')
            subprocess.run(command(args,record,output),cwd=ROOT,check=True)
            report(args,records,output)


if __name__=='__main__':main()
