"""Uniform five-task frequency supervision, independent of task identity."""
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import torch

from experiments.frequency_loss import run as queue,calibrate as calibration,train,evaluate
from experiments.frequency_loss.runtime import ROOT,source_digest as parent_digest
from experiments.frequency_loss.losses import output_gradient_statistics
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest

TASKS = (1,3,4,5,6)
ORIGINAL_RECIPE = calibration.recipe
MODULE = 'experiments.frequency_loss_all'


def source_digest():
    files = [Path(__file__),ROOT/'scripts/run_frequency_loss_all.sh',ROOT/'scripts/evaluate_frequency_loss_all.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))


def recipe(cfg):
    result = ORIGINAL_RECIPE(cfg)
    result.update(version=2,tasks=list(TASKS),
        selection='equal numbers of training sampler crops from ALL five families; one coefficient shared across tasks; no validation/test targets')
    return result


def calibrate(cfg,device='cpu'):
    path = Path(cfg['calibration_path'])
    if path.exists():
        return calibration.load_calibration(cfg)
    if cfg['frequency_loss_scope'] != 'all':
        raise RuntimeError('Uniform study requires all-task frequency supervision')
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Source checkpoint changed')
    device = torch.device(device);torch.manual_seed(cfg['seed'])
    net = calibration.AdaIR(configuration='star_encoder_transfer_l2_joint').to(device).eval().requires_grad_(False)
    state = calibration.clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True))
    net.load_state_dict(state)
    dataset = calibration.FiveTaskDataset(calibration.dataset_args(cfg,'train'))
    if not dataset.is_training:
        raise RuntimeError('Calibration must use training split only')
    dataset.sampler.set_epoch(cfg['source_epoch'])
    counts = {task:0 for task in TASKS}; records = []
    previous = torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest')
    try:
        for key in dataset.sampler:
            task = int(dataset.sample_ids[key[0]]['de_type'])
            if task not in counts or counts[task] >= cfg['calibration_per_task']:
                continue
            meta,image,target = dataset[key]
            image,target = image[None].to(device),target[None].to(device)
            with torch.no_grad(),torch.autocast(device_type=device.type,enabled=False):
                prediction = net(image.float())
            stats = output_gradient_statistics(prediction,target)
            records.append(dict(task=task,image=str(meta[0]),draw=list(key),**stats));counts[task] += 1
            print(f'All-task calibration {len(records)}/{5*cfg["calibration_per_task"]}, task{task}',flush=True)
            if all(n == cfg['calibration_per_task'] for n in counts.values()):
                break
    finally:
        torch.set_float32_matmul_precision(previous)
    if any(n != cfg['calibration_per_task'] for n in counts.values()):
        raise RuntimeError('Insufficient calibration samples for one or more tasks')
    weights,ratios,by_task = {},{},{}
    for kind in ('fft','focal'):
        median = statistics.median(r[kind]['gradient_ratio'] for r in records)
        if not math.isfinite(median) or median <= 1e-12:
            raise RuntimeError('Degenerate spectral gradient')
        weights[kind] = min(cfg['frequency_gradient_ratio']/median,cfg['maximum_frequency_weight'])
        ratios[kind] = weights[kind]*median
        by_task[kind] = {str(task):weights[kind]*statistics.median(
            r[kind]['gradient_ratio'] for r in records if r['task']==task) for task in TASKS}
    data = dict(recipe=recipe(cfg),fingerprint=protocol_digest(recipe(cfg)),records=records,weights=weights,
        achieved_median_output_gradient_ratio=ratios,per_task_output_gradient_ratio=by_task,
        note='One fixed coefficient per loss arm shared by ALL tasks; equal five-family training-only calibration. '
             'Task IDs only stratify calibration/sampling/reporting, not the loss formula or model input. '
             'Output-gradient balance does not guarantee parameter-gradient balance.')
    data['integrity'] = protocol_digest(data);atomic_json(path,data)
    print('All-task fixed coefficients: '+json.dumps(weights),flush=True)
    return data


@contextmanager
def uniform_entrypoints():
    old = dict(parser=queue.parser,configurations=queue.configurations,command=queue.command,
        source=queue.source_digest,calibrate=queue.calibrate,recipe=calibration.recipe,
        train_source=train.source_digest,evaluate_source=evaluate.source_digest)
    def parser():
        p = old['parser']();p.set_defaults(tag='frequency-loss-all-v1',frequency_scope='all');return p
    def configurations(args):
        if args.frequency_scope != 'all':
            raise ValueError('This study uses the same spectral objective for every task')
        jobs = old['configurations'](args)
        for cfg in jobs:
            cfg.update(uniform_frequency_version=1,calibration_tasks=list(TASKS),
                supervision='same L1 plus spectral formula and coefficient for ALL five tasks; no task-conditioned loss mask')
            cfg.pop('study_fingerprint');cfg['study_fingerprint'] = protocol_digest(cfg)
        return jobs
    def command(*a,**kw):
        argv = old['command'](*a,**kw);argv[3] = MODULE;return argv
    queue.parser = parser;queue.configurations = configurations;queue.command = command
    queue.source_digest = source_digest;queue.calibrate = calibrate;calibration.recipe = recipe
    train.source_digest = source_digest;evaluate.source_digest = source_digest
    try:
        yield
    finally:
        queue.parser = old['parser'];queue.configurations = old['configurations'];queue.command = old['command']
        queue.source_digest = old['source'];queue.calibrate = old['calibrate'];calibration.recipe = old['recipe']
        train.source_digest = old['train_source'];evaluate.source_digest = old['evaluate_source']


def evaluation_queue(args):
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.tag) or args.epochs<5 or args.epochs%5
            or len(set(args.arms))!=len(args.arms) or len(set(args.which))!=len(args.which)):
        raise ValueError('Invalid uniform-frequency evaluation identity/budget')
    output = ROOT/'experiment_results/frequency_loss'/args.tag
    jobs = queue.configurations(args);commands = []
    for cfg in jobs:
        path = Path(cfg['report_directory'])/'configuration.json'
        if not path.exists() or json.loads(path.read_text()) != cfg:
            raise RuntimeError('Missing or changed uniform-frequency configuration')
        for argv in queue.base.evaluation_commands(args,cfg):
            argv[3] = MODULE;commands.append(argv);print(shlex.join(argv),flush=True)
    if args.dry_run:
        return
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for argv in commands:
            queue.ensure_gpu_idle();subprocess.run(argv,cwd=ROOT,check=True)


def main():
    with uniform_entrypoints():
        if '--study-config' in sys.argv:
            train.main()
        elif '--ckpt' in sys.argv:
            evaluate.main()
        else:
            args = queue.parser().parse_args()
            if args.phase == 'evaluate':evaluation_queue(args)
            else:queue.main()


if __name__ == '__main__':main()
