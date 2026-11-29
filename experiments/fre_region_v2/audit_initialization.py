"""No-training CPU audit of official transfer, shared carrier and A/B/C start."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import torch
from experiments.conditional_aflb.data import inventory, split_records, RestorationDataset
from experiments.fre_region.model import AdaIR as SoftCarrier
from net.model_original import AdaIR as Original
from evaluate_experiment import clean_state_dict, load_checkpoint
from .model import AdaIR
from .operators import ARMS
from .runtime import ROOT, atomic_json


def score(output, target):
    return -10*math.log10(max(float((output.clamp(0, 1)-target).square().mean()), 1e-12))


@torch.inference_mode()
def audit(args):
    if args.per_task < 1: raise ValueError('Positive per-task count required')
    torch.set_num_threads(2)
    device = torch.device('cpu')  # Never contend with an ongoing CUDA training job.
    if args.manifest:
        records = json.loads(args.manifest.read_text())['validation']
    else:
        records, _ = inventory(args.train_root, (25,))
        _, records = split_records(records, .1, args.seed)
    selected = []
    for task in ('denoise_25', 'derain', 'dehaze', 'deblur', 'enhance'):
        rows = [r for r in records if r['task'] == task][:args.per_task]
        if not rows: raise ValueError(f'Missing holdout task: {task}')
        selected.extend(rows)
    dataset = RestorationDataset(selected, args.patch_size, args.seed, False)
    state = clean_state_dict(load_checkpoint(args.init_backbone))
    official = Original().to(device).eval(); official.load_state_dict(state, strict=True)
    torch.manual_seed(args.seed)
    carrier = SoftCarrier(arm='control').to(device).eval(); carrier.initialize_original(state)
    cases = []
    for i in range(len(dataset)):
        task, image, target = dataset[i]; image, target = image[None], target[None]
        reference, control = official(image), carrier(image)
        cases.append((task, image, target, reference, control))
    del official, carrier
    report = dict(protocol='Fixed TRAIN holdout crops, CPU FP32, zero optimizer updates; NOT test-set metrics',
                  source=str(args.init_backbone), per_task=args.per_task, arms={})
    for arm in ARMS:
        torch.manual_seed(args.seed)
        net = AdaIR(arm=arm, window=args.window).to(device).eval()
        transfer = net.initialize_original(state)
        native = net.state_dict()
        retained = [name for name in state if name in native]
        if any(not torch.equal(state[name], native[name]) for name in retained):
            raise RuntimeError('An original retained parameter was changed during transfer')
        rows, groups, max_error = [], defaultdict(list), 0.
        for task, image, target, reference, control in cases:
            output = net(image)
            difference = float((output-control).abs().max()); max_error = max(max_error, difference)
            row = dict(task=task, official_psnr=score(reference, target), control_psnr=score(control, target),
                       psnr=score(output, target), max_abs_vs_control=difference)
            rows.append(row); groups[task].append(row)
        tasks = {task: dict(count=len(values),
            official_psnr=sum(r['official_psnr'] for r in values)/len(values),
            soft_control_psnr=sum(r['control_psnr'] for r in values)/len(values),
            psnr=sum(r['psnr'] for r in values)/len(values),
            delta_vs_official=sum(r['psnr']-r['official_psnr'] for r in values)/len(values),
            delta_vs_control=sum(r['psnr']-r['control_psnr'] for r in values)/len(values))
            for task, values in groups.items()}
        report['arms'][arm] = dict(parameters=net.parameter_summary(), copied_original_tensors=len(retained),
            removed_original_tensors=transfer['removed_original_tensors'], max_abs_vs_control=max_error,
            tasks=tasks, samples=rows)
        print('INITIALIZATION_AUDIT '+json.dumps(dict(arm=arm, **report['arms'][arm])), flush=True)
        if arm == 'global' and max_error > 2e-5:
            raise RuntimeError('A does not match its common soft carrier; investigate before training')
        del net
    if args.output: atomic_json(args.output, report)
    print('No fitting or training performed. '+('Report explicitly saved.' if args.output else 'No result files written.'), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--train-root', type=Path, default=ROOT/'data_reduced/Train')
    p.add_argument('--init-backbone', type=Path, default=ROOT/'ckpt/adair5d.ckpt')
    p.add_argument('--per-task', type=int, default=1)
    p.add_argument('--patch-size', type=int, default=128)
    p.add_argument('--seed', type=int, default=20261013)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--output', type=Path, help='Optional explicit report destination; otherwise read-only')
    audit(p.parse_args())


if __name__ == '__main__': main()
