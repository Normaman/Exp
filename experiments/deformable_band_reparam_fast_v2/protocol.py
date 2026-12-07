"""Explicit numerical policy shared by the benchmark and formal continuation."""
import os
from pathlib import Path

import torch

from experiments.coherent_band_recovery.training import identity
from experiments.deformable_band_reparam.run import ROOT
from experiments.deformable_band_reparam_fast.resume import runtime_descriptor as legacy_descriptor
from utils.evaluation_progress import file_digest


def configure_formal_runtime():
    # Must precede the first CUDA operation in BOTH separate child processes.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return numerical_flags()


def numerical_flags():
    return dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        cpu_threads=torch.get_num_threads())


def runtime_descriptor(settings):
    # Also pin the unchanged V1 implementation that supplies the math/cache.
    legacy = legacy_descriptor(settings)
    return dict(version=2, settings=settings, base_operator='UNCHANGED; runtime only',
        implementation={**legacy['implementation'], **{
            str(p.relative_to(ROOT)): file_digest(p)
            for p in sorted(Path(__file__).parent.glob('*.py'))}})


def validate_previous(payload, total_epochs):
    old = payload.get('deformable_band_reparam_fast')
    new = payload.get('deformable_band_reparam_fast_v2')
    previous = new or old
    if new is not None and old != new:
        raise RuntimeError('Inconsistent V2/legacy runtime checkpoint markers')
    if previous is None:
        return None
    descriptor = previous['runtime']
    expected = (runtime_descriptor if descriptor.get('version') == 2 else legacy_descriptor)(descriptor['settings'])
    if descriptor != expected:
        raise RuntimeError('Previously pinned runtime code changed; refusing unsafe migration')
    if total_epochs < int(previous['total_epochs']):
        raise RuntimeError('Refusing to reduce the saved total epoch limit')
    return previous


def validate_selection(cfg, record):
    if (record.get('version') != 2 or record.get('runtime') != runtime_descriptor(record.get('selected'))
            or record.get('base_recipe_sha256') != identity(cfg)):
        raise RuntimeError('Changed V2 selection code or base recipe')


def select_stable_candidate(rows, minimum_gain=.05):
    """Reject noise: EVERY paired round must beat native by at least 5%."""
    eligible = []
    for row in rows:
        pairs = row.get('pairs', [])
        if row.get('status') != 'passed' or len(pairs) < 2:
            continue
        gains = [1 - p['candidate']['seconds_per_update'] / p['native']['seconds_per_update'] for p in pairs]
        if all(gain >= minimum_gain for gain in gains):
            seconds = sum(p['candidate']['seconds_per_update'] for p in pairs) / len(pairs)
            memory = max(p['candidate']['peak_reserved_bytes'] for p in pairs)
            eligible.append((seconds, memory, row))
    if not eligible:
        return None
    fastest = min(x[0] for x in eligible)
    # Differences below 1% are ties; prefer the lower-memory configuration.
    return min((x for x in eligible if x[0] <= fastest * 1.01), key=lambda x: x[1])[2]
