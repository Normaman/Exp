"""Offline, matched L1 training for the three Fre-synthesis ablation arms."""
import argparse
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
from experiments.fre_region_v2.train import train_epoch, validate as validate_with_diagnostics
from .model import AdaIR
from .runtime import (ROOT, atomic_checkpoint, atomic_json, check_configuration,
                      digest, file_digest, native_checkpoint)


class BalancedSampler(Sampler):
    """Equal task probability with deterministic replacement draws per epoch."""
    def __init__(self, dataset, samples, seed):
        self.dataset, self.samples, self.seed, self.epoch = dataset, samples, seed, 0

    def __len__(self):
        return self.samples

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        task_ids = torch.randint(len(self.dataset.groups), (self.samples,), generator=generator)
        for draw, task in enumerate(task_ids.tolist()):
            start = self.dataset.ends[task-1] if task else 0
            count = self.dataset.ends[task] - start
            index = start + int(torch.randint(count, (), generator=generator))
            yield index, self.epoch * self.samples + draw


def optimizer_groups(net, cfg):
    grouped = {'backbone': [], 'frequency': [], 'new_modules': []}
    for name, parameter in net.named_parameters():
        if not parameter.requires_grad:
            continue
        if net.is_new_parameter(name):
            key = 'new_modules'
        elif name.startswith(('fre1.', 'fre2.', 'fre3.')):
            key = 'frequency'
        else:
            key = 'backbone'
        grouped[key].append(parameter)
    rates = dict(backbone=cfg['backbone_lr'], frequency=cfg['frequency_lr'],
                 new_modules=cfg['new_module_lr'])
    return [dict(params=params, name=name, lr=rates[name], lr_scale=rates[name]/cfg['lr'])
            for name, params in grouped.items() if params]


@torch.inference_mode()
def interventions(net, loader, device, per_task=1):
    if net.arm != 'synthesis' or per_task == 0:
        return []
    counts, rows = Counter(), []
    net.eval()
    try:
        for index, (tasks, image, target) in enumerate(loader):
            task = tasks[0]
            if task not in ('denoise_25', 'derain') or counts[task] >= per_task:
                continue
            counts[task] += 1
            image, target = image.to(device), target.to(device)
            net.set_intervention('native')
            native = net(image).float().clamp(0, 1)
            native_score = -10 * math.log10(max(float((native-target).square().mean()), 1e-12))
            for scale in (1, 2, 3):
                for mode in ('off', 'shuffle'):
                    net.set_intervention(mode, scales=(scale,))
                    changed = net(image).float().clamp(0, 1)
                    score = -10 * math.log10(max(float((changed-target).square().mean()), 1e-12))
                    rows.append(dict(task=task, sample=counts[task], validation_index=index,
                        scale=scale, intervention=mode, delta_psnr=score-native_score,
                        output_change_rms=float((changed-native).square().mean().sqrt())))
            net.set_intervention('native')
            if len(counts) == 2 and min(counts.values()) >= per_task:
                break
    finally:
        net.set_intervention('native')
    return rows


def rng_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], device)


def run(cfg, manifest, resume=False, until_epoch=None, device_name='cuda:0'):
    check_configuration(cfg)
    if cfg['split_sha256'] != digest(manifest):
        raise RuntimeError('Training/validation manifest changed')
    result_dir = ROOT / 'experiment_results/fre_synthesis' / cfg['tag'] / cfg['arm']
    checkpoint_dir = ROOT / 'experiment_checkpoints' / f'{cfg["tag"]}-{cfg["arm"]}'
    last_path = checkpoint_dir / 'last.ckpt'
    if last_path.exists() and not resume:
        raise RuntimeError(f'Checkpoint already exists; use --resume: {last_path}')
    if resume and not last_path.is_file():
        raise FileNotFoundError(last_path)
    end_epoch = cfg['epochs'] if until_epoch is None else until_epoch
    if not 1 <= end_epoch <= cfg['epochs']:
        raise ValueError('Invalid epoch boundary')
    if resume:
        saved, recorded = native_checkpoint(last_path)
        if recorded != cfg:
            raise RuntimeError('Resume recipe differs from saved checkpoint')
        if saved['completed_epochs'] == cfg['epochs']:
            print(f'{cfg["arm"]}: all {cfg["epochs"]} epochs are complete; skipped.', flush=True)
            return
        del saved

    device = torch.device(device_name)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Formal training requires CUDA; use CPU only for dry-run or evaluation diagnostics')
    torch.cuda.set_device(device)
    if cfg['precision'] == 'bf16-mixed' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 is unsupported by this GPU; choose --precision 32-true')
    random.seed(cfg['seed']); np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    training = RestorationDataset(manifest['train'], cfg['patch_size'], cfg['seed'])
    validation = RestorationDataset(manifest['validation'], cfg['patch_size'], cfg['seed'], False)
    sampler = BalancedSampler(training, cfg['samples_per_epoch'], cfg['seed'])
    generator = torch.Generator().manual_seed(cfg['seed'])
    loader_kwargs = dict(num_workers=cfg['num_workers'], pin_memory=True,
                         persistent_workers=cfg['num_workers'] > 0, generator=generator)
    train_loader = DataLoader(training, batch_size=cfg['batch_size'], sampler=sampler, **loader_kwargs)
    validation_loader = DataLoader(validation, batch_size=1, **loader_kwargs)

    net = AdaIR(arm=cfg['arm'], activation_checkpoint=cfg['activation_checkpoint']).to(device)
    if not resume:
        if file_digest(cfg['init_backbone']) != cfg['init_sha256']:
            raise RuntimeError('Official source checkpoint changed since recipe creation')
        from evaluate_experiment import clean_state_dict, load_checkpoint
        state = clean_state_dict(load_checkpoint(Path(cfg['init_backbone'])))
        transfer = net.initialize_original(state)
        atomic_json(result_dir / 'initialization.json', transfer)
        from net.model_original import AdaIR as Original
        source = Original().to(device)
        source.load_state_dict(state, strict=True)
        source_metrics = validate_with_diagnostics(source, validation_loader, device)
        atomic_json(result_dir / 'source_validation.json', source_metrics)
        del source, state
        torch.cuda.empty_cache()
    else:
        source_metrics = None

    optimizer = torch.optim.AdamW(optimizer_groups(net, cfg), lr=cfg['lr'],
                                  weight_decay=cfg['weight_decay'])
    start, updates, best, history = 0, 0, None, []
    if resume:
        payload, recorded = native_checkpoint(last_path)
        if recorded != cfg:
            raise RuntimeError('Resume configuration mismatch')
        net.load_state_dict(payload['state_dict'], strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        start, updates = payload['completed_epochs'], payload['successful_updates']
        best, history = payload['best_score'], payload['history']
        restore_rng(payload['rng'], device)
    if start > end_epoch:
        raise ValueError('Saved checkpoint is later than requested boundary')

    atomic_json(result_dir / 'parameters.json', net.parameter_summary())
    source_path = result_dir / 'source_validation.json'
    if source_metrics is None and source_path.exists():
        source_metrics = json.loads(source_path.read_text())
    if start == 0:
        initial = validate_with_diagnostics(net, validation_loader, device)
        if source_metrics:
            initial['delta_vs_official'] = {
                task: row['psnr']-source_metrics['tasks'][task]['psnr']
                for task, row in initial['tasks'].items()}
        atomic_json(result_dir / 'initial_validation.json', initial)
        print('Epoch-zero validation (not trained): ' + json.dumps(initial, ensure_ascii=False), flush=True)

    updates_per_epoch = cfg['samples_per_epoch'] // (cfg['batch_size'] * cfg['accumulate'])
    print(json.dumps(dict(arm=cfg['arm'], parameters=net.parameter_summary(),
        microbatches=len(train_loader), updates_per_epoch=updates_per_epoch,
        effective_batch=cfg['batch_size']*cfg['accumulate'], task_sampling='five tasks equal; sigma25 only',
        learning_rates={group['name']: group['lr'] for group in optimizer.param_groups}),
        ensure_ascii=False), flush=True)

    for epoch in range(start, end_epoch):
        sampler.epoch = epoch
        began = time.monotonic()
        print(f'Fre-synthesis {cfg["arm"]} epoch {epoch+1}/{cfg["epochs"]}', flush=True)
        updates, losses = train_epoch(net, train_loader, optimizer, cfg, device, updates)
        metrics = validate_with_diagnostics(net, validation_loader, device)
        if source_metrics:
            metrics['delta_vs_official'] = {
                task: row['psnr']-source_metrics['tasks'][task]['psnr']
                for task, row in metrics['tasks'].items()}
        row = dict(epoch=epoch+1, updates=updates, losses=losses, validation=metrics,
                   group_lrs={group['name']: group['lr'] for group in optimizer.param_groups},
                   diagnostics=net.diagnostics(), seconds=time.monotonic()-began)
        if (epoch+1) % 5 == 0:
            row['interventions'] = interventions(net, validation_loader, device, cfg['audit_per_task'])
        history.append(row)
        improved = best is None or metrics['macro_psnr'] > best
        if improved:
            best = metrics['macro_psnr']
        payload = dict(hyper_parameters=dict(model_variant=cfg['model_variant'], study_configuration=cfg),
            state_dict=net.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state(device),
            completed_epochs=epoch+1, successful_updates=updates, best_score=best, history=history)
        if improved:
            atomic_checkpoint(checkpoint_dir / 'best.ckpt', payload)
        atomic_checkpoint(last_path, payload)
        atomic_json(result_dir / 'history.json', history)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if (epoch+1) % 5 == 0:
            report = dict(epoch=epoch+1,
                recent5_macro_psnr=float(np.mean([r['validation']['macro_psnr'] for r in history[-5:]])),
                previous5_macro_psnr=(float(np.mean([r['validation']['macro_psnr'] for r in history[-10:-5]]))
                                      if len(history) >= 10 else None),
                note='Report only; no automatic stop or learning-rate change. Validation is not test performance.')
            atomic_json(result_dir / f'report-{epoch+1:03d}.json', report)
            print('Five-epoch report:', report, flush=True)

    atomic_json(result_dir / ('training_complete.json' if end_epoch == cfg['epochs'] else 'segment_complete.json'),
        dict(completed_epochs=end_epoch, total_epochs=cfg['epochs'], successful_updates=updates,
             best_score=best, note='Segment end is not a convergence claim'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-config', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--until-epoch', type=int)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    cfg = json.loads(args.study_config.read_text())
    manifest = json.loads(Path(cfg['manifest']).read_text())
    run(cfg, manifest, args.resume, args.until_epoch, args.device)


if __name__ == '__main__':
    main()
