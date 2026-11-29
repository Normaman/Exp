"""Offline all-active-parameter L1 training; no task-conditioned inference."""
import argparse
import inspect
import sys
from contextlib import nullcontext
from collections import Counter
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm
from experiments.conditional_aflb.data import RestorationDataset
from experiments.conditional_aflb.train import train_epoch, validate as base_validate, rng_state, restore_rng
from .model import AdaIR
from .runtime import ROOT, atomic_json, atomic_checkpoint, check_configuration, native_checkpoint, file_digest, digest


class BalancedSampler(Sampler):
    """Equal task probabilities, explicit fixed draw budget, deterministic epochs.

    Samples with replacement; NOT a guarantee every source image is visited in
    an epoch. Draw position enters the augmentation seed, including duplicates.
    """
    def __init__(self, dataset, samples, seed):
        self.dataset, self.samples, self.seed, self.epoch = dataset, samples, seed, 0

    def __len__(self): return self.samples

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed+self.epoch)
        tasks = torch.randint(len(self.dataset.groups), (self.samples,), generator=gen)
        for draw, task in enumerate(tasks.tolist()):
            start = self.dataset.ends[task-1] if task else 0
            count = self.dataset.ends[task]-start
            index = start+int(torch.randint(count, (), generator=gen))
            yield index, self.epoch*self.samples+draw


def optimizer_groups(net, cfg):
    groups = {'backbone': [], 'frequency_shared': [], 'new_modules': []}
    for name, p in net.named_parameters():
        if not p.requires_grad: continue
        group = ('new_modules' if net.is_new_parameter(name) else
                 'frequency_shared' if name.startswith(('fre1.', 'fre2.', 'fre3.')) else 'backbone')
        groups[group].append(p)
    rates = dict(backbone=cfg['backbone_lr'], frequency_shared=cfg['frequency_lr'], new_modules=cfg['new_module_lr'])
    return [dict(params=values, name=key, lr=rates[key], lr_scale=rates[key]/cfg['lr'])
            for key, values in groups.items() if values]


def validate(net, loader, device):
    """Keep the existing RGB metric protocol; average alpha statistics by task."""
    if not hasattr(net, 'diagnostics'): return base_validate(net, loader, device)
    sums, counts, active = {}, Counter(), {}

    def batches():
        for batch in loader:
            active['task'] = batch[0][0]
            yield batch

    def collect(module, inputs, output):
        task = active['task']; counts[task] += 1
        values = sums.setdefault(task, {})
        for key, value in module.diagnostics().items(): values[key] = values.get(key, 0.)+value

    handle = net.register_forward_hook(collect)
    try: metrics = base_validate(net, batches(), device)
    finally: handle.remove()
    metrics['attention_diagnostics_by_task'] = {
        task: {key: value/counts[task] for key, value in values.items()} for task, values in sums.items()}
    return metrics


@torch.inference_mode()
def interventions(net, loader, device, per_task=1):
    if net.arm == 'global' or per_task == 0: return []
    rows, counts = [], Counter()
    net.eval()
    try:
        for index, (tasks, image, target) in enumerate(loader):
            task = tasks[0]
            if counts[task] >= per_task: continue
            counts[task] += 1
            image, target = image.to(device), target.to(device)
            net.set_intervention('native'); native = net(image).float().clamp(0, 1)
            score = -10*math.log10(max(float((native-target).square().mean()), 1e-12))
            # One scale at a time; no hidden simultaneous three-scale change.
            modes = ('global_only', 'regional_only', 'fixed_alpha', 'shuffle_condition') if net.arm == 'condition' else ('global_only', 'regional_only')
            for scale in (1, 2, 3):
                for mode in modes:
                    net.set_intervention(mode, scales=(scale,))
                    output = net(image).float().clamp(0, 1)
                    changed = -10*math.log10(max(float((output-target).square().mean()), 1e-12))
                    rows.append(dict(task=task, sample=counts[task], validation_index=index, scale=scale,
                        intervention=mode, delta_psnr=changed-score,
                        output_change_rms=float((output-native).square().mean().sqrt())))
            if len(counts) == 5 and min(counts.values()) >= per_task: break
    finally: net.set_intervention('native')
    return rows


def run(cfg, manifest, resume=False, until_epoch=None, device_name='cuda:0'):
    check_configuration(cfg)
    if cfg['split_sha256'] != digest(manifest):
        raise RuntimeError('Training/validation manifest changed')
    directory = ROOT/'experiment_results/fre_region_v2'/cfg['tag']/cfg['arm']
    checkpoints = ROOT/'experiment_checkpoints'/f'{cfg["tag"]}-{cfg["arm"]}'
    last = checkpoints/'last.ckpt'
    if last.exists() and not resume: raise RuntimeError(f'Existing training: use --resume, do not overwrite {last}')
    if resume and not last.is_file(): raise FileNotFoundError(last)
    end = cfg['epochs'] if until_epoch is None else until_epoch
    if not 1 <= end <= cfg['epochs']: raise ValueError('Invalid execution boundary')
    if resume:
        saved, recorded = native_checkpoint(last)
        if recorded != cfg: raise RuntimeError('Resume recipe differs')
        if saved['completed_epochs'] == cfg['epochs']:
            print(f'{cfg["arm"]}: all {cfg["epochs"]} epochs already complete; skipped.', flush=True)
            return
        del saved
    device = torch.device(device_name)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Formal training requires CUDA; CPU is reserved for unit tests/dry run')
    torch.cuda.set_device(device)
    if cfg['precision'] == 'bf16-mixed' and not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 unsupported')
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    training = RestorationDataset(manifest['train'], cfg['patch_size'], cfg['seed'])
    validation = RestorationDataset(manifest['validation'], cfg['patch_size'], cfg['seed'], False)
    sampler = BalancedSampler(training, cfg['samples_per_epoch'], cfg['seed'])
    generator = torch.Generator().manual_seed(cfg['seed'])
    common = dict(num_workers=cfg['num_workers'], pin_memory=True,
                  persistent_workers=cfg['num_workers'] > 0, generator=generator)
    loader = DataLoader(training, batch_size=cfg['batch_size'], sampler=sampler, **common)
    val_loader = DataLoader(validation, batch_size=1, **common)
    net = AdaIR(arm=cfg['arm'], window=cfg['window'], activation_checkpoint=cfg['activation_checkpoint']).to(device)
    if not resume and cfg['init_backbone']:
        from evaluate_experiment import clean_state_dict, load_checkpoint
        if file_digest(cfg['init_backbone']) != cfg['init_sha256']: raise RuntimeError('Source weights changed')
        state = clean_state_dict(load_checkpoint(Path(cfg['init_backbone'])))
        transfer = net.initialize_original(state)
        atomic_json(directory/'initialization.json', transfer)
        # A damaged replacement initialization is NOT called an improvement.
        from net.model_original import AdaIR as Original
        source = Original().to(device); source.load_state_dict(state, strict=True)
        source_metrics = validate(source, val_loader, device)
        atomic_json(directory/'source_validation.json', source_metrics)
        del source, state; torch.cuda.empty_cache()
    # No teacher fitting or hidden backbone freezing. A/B unused conditioners are frozen. Fresh AdamW for transfer, native
    # optimizer + RNG + update count restored only on actual resume.
    optimizer = torch.optim.AdamW(optimizer_groups(net, cfg), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    start, updates, best, history = 0, 0, None, []
    if resume:
        payload, recorded = native_checkpoint(last)
        if recorded != cfg: raise RuntimeError('Resume recipe differs')
        net.load_state_dict(payload['state_dict'], strict=True); optimizer.load_state_dict(payload['optimizer'])
        start, updates, best, history = payload['completed_epochs'], payload['successful_updates'], payload['best_score'], payload['history']
        restore_rng(payload['rng'], device)
    if start > end: raise ValueError('Saved checkpoint is later than requested boundary')
    atomic_json(directory/'parameters.json', net.parameter_summary())
    source_path = directory/'source_validation.json'
    source_metrics = json.loads(source_path.read_text()) if source_path.exists() else None
    if not start:
        initial = validate(net, val_loader, device)
        if source_metrics:
            initial['delta_vs_official'] = {t: row['psnr']-source_metrics['tasks'][t]['psnr'] for t, row in initial['tasks'].items()}
        atomic_json(directory/'initial_validation.json', initial)
        print('Epoch-zero validation (not trained): '+json.dumps(initial), flush=True)
    print(json.dumps(dict(arm=cfg['arm'], parameters=net.parameter_summary(), microbatches=len(loader),
        updates_per_epoch=math.ceil(len(loader)/cfg['accumulate']), effective_batch=cfg['batch_size']*cfg['accumulate'],
        task_probability='20% each; sigma25 only', selection='Equal-five fixed holdout crop mean PSNR',
        rates={g['name']: g['lr'] for g in optimizer.param_groups}), ensure_ascii=False), flush=True)
    for epoch in range(start, end):
        sampler.epoch = epoch; began = time.monotonic()
        print(f'Fre-region {cfg["arm"]} epoch {epoch+1}/{cfg["epochs"]}', flush=True)
        bar = tqdm(total=len(loader), desc=f'Epoch {epoch+1}/{cfg["epochs"]}', dynamic_ncols=True, file=sys.stdout) if sys.stdout.isatty() and 'progress' in inspect.signature(train_epoch).parameters else nullcontext()
        with bar as progress:
            options = dict(progress=progress) if 'progress' in inspect.signature(train_epoch).parameters else {}
            updates, losses = train_epoch(net, loader, optimizer, cfg, device, updates, **options)
        metrics = validate(net, val_loader, device)
        if source_metrics:
            metrics['delta_vs_official'] = {t: row['psnr']-source_metrics['tasks'][t]['psnr'] for t, row in metrics['tasks'].items()}
        row = dict(epoch=epoch+1, updates=updates, losses=losses, validation=metrics,
                   group_lrs={g['name']: g['lr'] for g in optimizer.param_groups},
                   diagnostics=net.diagnostics(), seconds=time.monotonic()-began)
        if (epoch+1) % 5 == 0:
            row['interventions'] = interventions(net, val_loader, device, cfg['audit_per_task'])
        history.append(row)
        improved = best is None or metrics['macro_psnr'] > best
        if improved: best = metrics['macro_psnr']
        payload = dict(hyper_parameters=dict(model_variant=cfg['model_variant'], study_configuration=cfg),
            state_dict=net.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state(device),
            completed_epochs=epoch+1, successful_updates=updates, best_score=best, history=history)
        if improved: atomic_checkpoint(checkpoints/'best.ckpt', payload)
        atomic_checkpoint(last, payload); atomic_json(directory/'history.json', history)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if (epoch+1) % 5 == 0:
            report = dict(epoch=epoch+1, recent5=float(np.mean([r['validation']['macro_psnr'] for r in history[-5:]])),
                previous5=float(np.mean([r['validation']['macro_psnr'] for r in history[-10:-5]])) if len(history) >= 10 else None,
                note='Report only: NO automatic early stop or LR reduction. Crop validation is NOT test performance.')
            atomic_json(directory/f'report-{epoch+1:03d}.json', report); print('Five-epoch report:', report, flush=True)
    atomic_json(directory/('training_complete.json' if end == cfg['epochs'] else 'segment_complete.json'),
                dict(completed_epochs=end, total_epochs=cfg['epochs'], successful_updates=updates, best_score=best))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-config', type=Path, required=True)
    p.add_argument('--resume', action='store_true'); p.add_argument('--until-epoch', type=int)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args(); cfg = json.loads(args.study_config.read_text())
    manifest = json.loads(Path(cfg['manifest']).read_text())
    run(cfg, manifest, args.resume, args.until_epoch, args.device)


if __name__ == '__main__': main()
