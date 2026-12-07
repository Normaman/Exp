"""Disposable full AdamW updates; never save probe weights or modify last.ckpt."""
import argparse
import copy
import gc
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.coherent_band_recovery.training import identity
from experiments.cross_band_kernel.run import verify_recipe
from experiments.deformable_band_reparam import train as native
from experiments.deformable_band_reparam.model import AdaIR, optimizer_groups
from experiments.deformable_band_reparam_fast.benchmark import equivalence
from experiments.deformable_band_reparam_fast.resume import inspect_checkpoint
from experiments.deformable_band_reparam_fast.runtime import install, restore_native
from utils.evaluation_progress import atomic_json, file_digest
from .protocol import configure_formal_runtime, numerical_flags, runtime_descriptor, select_stable_candidate, validate_previous


CANDIDATES = (
    dict(row_chunk=8, checkpoint_levels=[1, 2, 3]),
    dict(row_chunk=16, checkpoint_levels=[1, 2, 3]),
    dict(row_chunk=32, checkpoint_levels=[3]),
    dict(row_chunk=32, checkpoint_levels=[]),
)


def real_batches(cfg, start_epoch, count):
    data = native.StudyData(cfg, start_epoch)
    data.setup('fit')
    # Same sampler, seed, crop dataset and batches; workers exit after caching.
    loader = DataLoader(data.trainset, batch_size=cfg['batch_size'], sampler=data.sampler,
        shuffle=False, drop_last=True, num_workers=cfg['num_workers'], persistent_workers=False,
        pin_memory=True, generator=torch.Generator().manual_seed(cfg['seed']))
    iterator = iter(loader)
    try:
        rows = []
        for _ in range(count):
            _, image, target = next(iterator)
            rows.append((image, target))
        if data.sampler.last_iterator_epoch != start_epoch:
            raise RuntimeError('Benchmark used the wrong sampling epoch')
        return rows
    finally:
        # DataLoader iterator destructor shuts down the temporary worker pool.
        del iterator, loader, data


def restored_optimizer(net, cfg, state):
    optimizer = torch.optim.AdamW(optimizer_groups(net, cfg['backbone_lr'], cfg['retained_lr'], cfg['new_lr']),
        betas=(.9, .999), eps=1e-8, weight_decay=.01)
    # deepcopy is necessary: CPU scalar step tensors may otherwise alias last.
    optimizer.load_state_dict(copy.deepcopy(state))
    return optimizer


def full_update(net, optimizer, batches, offset, cfg, device):
    optimizer.zero_grad(set_to_none=True)
    for index in range(cfg['accumulate']):
        image, target = batches[offset + index]
        image = image.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=cfg['precision'] == 'bf16-mixed'):
            prediction = net(image)
        with torch.autocast(device_type=device.type, enabled=False):
            loss = (prediction.float() - target.float()).abs().mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite disposable benchmark loss')
        (loss / cfg['accumulate']).backward()
    optimizer.step()


def time_candidate(net, cfg, weights, optimizer_state, settings, batches, warmup, timed):
    restore_native(net)
    net.load_state_dict(weights, strict=True)
    if settings is not None:
        install(net, settings)
    net.train()
    for i in (1, 2, 3):
        getattr(net, f'fre{i}').frequency_refine.collect_diagnostics = False
    net.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    optimizer = restored_optimizer(net, cfg, optimizer_state)
    device = next(net.parameters()).device
    try:
        for index in range(warmup):
            full_update(net, optimizer, batches, index * cfg['accumulate'], cfg, device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        for index in range(warmup, warmup + timed):
            full_update(net, optimizer, batches, index * cfg['accumulate'], cfg, device)
        torch.cuda.synchronize()
        return dict(seconds_per_update=(time.perf_counter() - begin) / timed,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(), flags=numerical_flags())
    finally:
        optimizer.zero_grad(set_to_none=True)
        del optimizer


def choose(cfg, payload, batches, warmup=2, timed=5, rounds=2):
    if warmup < 2 or timed < 5 or rounds < 2:
        raise ValueError('Require warmup>=2, timed>=5, paired rounds>=2')
    if cfg['precision'] not in ('bf16-mixed', '32-true'):
        raise ValueError('Only native BF16/no-scaler or FP32 supported')
    flags = configure_formal_runtime()
    weights = {k.removeprefix('net.'): v for k, v in payload['state_dict'].items()}
    net = AdaIR(configuration='deformable_band_reparam_' + cfg['arm'])
    net.load_state_dict(weights, strict=True)
    optimizer_groups(net, cfg['backbone_lr'], cfg['retained_lr'], cfg['new_lr'])
    net.cuda()
    safety = 2 * 1024**3
    total = torch.cuda.get_device_properties(0).total_memory
    rows = []
    try:
        for settings in CANDIDATES:
            row = dict(settings=settings, pairs=[], status='passed')
            try:
                restore_native(net)
                net.load_state_dict(weights, strict=True)
                row['equivalence'] = equivalence(net, settings, torch.device('cuda'))
                if not row['equivalence']['passed']:
                    row['status'] = 'equivalence_failed'
                else:
                    for round_index in range(rounds):
                        pair = {}
                        # Alternate order to reduce clock/thermal ordering bias.
                        order = ('native', 'candidate') if round_index % 2 == 0 else ('candidate', 'native')
                        for kind in order:
                            pair[kind] = time_candidate(net, cfg, weights, payload['optimizer_states'][0],
                                None if kind == 'native' else settings, batches, warmup, timed)
                            if pair[kind]['flags'] != flags:
                                raise RuntimeError('Timing policy differs from formal numerical flags')
                        row['pairs'].append(pair)
                    if any(p['candidate']['peak_reserved_bytes'] + safety >= total for p in row['pairs']):
                        row['status'] = 'insufficient_memory_margin'
            except torch.cuda.OutOfMemoryError:
                row['status'] = 'oom'
            finally:
                net.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
            rows.append(row)
            print('PAIRED FULL-UPDATE TIMING ' + json.dumps(row), flush=True)
        best = select_stable_candidate(rows)
        return dict(version=2, selected=None if best is None else best['settings'],
            reason='No candidate >=5% faster in EVERY paired round; native fallback' if best is None else
                'At least5% faster in EVERY paired round; near ties resolved by memory',
            flags=flags, candidates=rows, warmup_updates=warmup, timed_updates=timed, paired_rounds=rounds,
            minimum_gain=.05, memory_margin_bytes=safety, device=torch.cuda.get_device_name(0),
            torch_version=str(torch.__version__), precision=cfg['precision'], batch_size=cfg['batch_size'],
            accumulate=cfg['accumulate'], updates_per_epoch=cfg['updates_per_epoch'],
            scope='Cached real batches + H2D + forward + L1 + backward + RESTORED AdamW.step; '
                'excludes disk I/O, callbacks, logging and validation. NOT epoch throughput.',
            disposable_updates_only=True, formal_training_started=False,
            state_reset='Identical checkpoint model AND AdamW state before EVERY timing block; probe weights discarded')
    finally:
        restore_native(net)
        net.zero_grad(set_to_none=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--total-epochs', type=int, required=True)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--timed', type=int, default=5)
    p.add_argument('--rounds', type=int, default=2)
    args = p.parse_args()
    configure_formal_runtime()
    cfg = json.loads(args.config.read_text())
    verify_recipe(cfg)
    _, weights = native.directories(cfg)
    path = weights / 'last.ckpt'
    digest = file_digest(path)
    payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    start = inspect_checkpoint(cfg, payload)
    previous = validate_previous(payload, args.total_epochs)
    torch.manual_seed(cfg['seed'])
    batches = real_batches(cfg, start, (args.warmup + args.timed) * cfg['accumulate'])
    record = choose(cfg, payload, batches, args.warmup, args.timed, args.rounds)
    if file_digest(path) != digest:
        raise RuntimeError('last.ckpt changed during timing; refusing selection')
    record.update(base_recipe_sha256=identity(cfg), benchmark_checkpoint_sha256=digest,
        starting_completed_epoch=start, previous_runtime=previous,
        runtime=runtime_descriptor(record['selected']))
    atomic_json(args.output, record)
    print('V2 SELECTION: ' + json.dumps(record['selected']) + '; ' + record['reason'], flush=True)


if __name__ == '__main__':
    main()
