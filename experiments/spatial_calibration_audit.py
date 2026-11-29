"""Frozen, GT-assisted DIAGNOSTIC of spatial channel-transform calibration.

Only fre3 terminal channel attention is intervened. Both candidate outputs use
the CURRENT degraded-path V and the existing output projection. GT supplies a
proxy protection map, NEVER clean features/values. This is not blind inference,
not an upper bound, and not evidence that a learned gate can predict this map.
"""
import argparse
from contextlib import contextmanager
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from experiments.frequency_interaction_audit import write_csv, save_image
from experiments.relation_mechanism_audit import robust_stats
from experiments.relation_retention_audit import select_prior_samples
from experiments.relation_source_audit import record
from experiments.stage_structure_audit import metrics
from experiments.invariant_encoder.metrics import region_errors
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]
MODES = ('native', 'fixed', 'protected', 'matched_constant', 'shift_a', 'shift_b', 'permuted')


def protection_map(degraded, target, task_id, dilation=9):
    """Predeclared proxy, independent of any prediction/intervention outcome.

    Rain: GT top-quartile gradients AND input within 2/255 in a 3x3 area.
    Noise: GT top-quartile gradients only (NOT a near-clean/noise classifier).
    Dilate by nine INPUT pixels to allow a small spatial context. These same
    GT-based region proxies also enter evaluation: this is selection-biased
    mechanism exploration, NOT an independent benchmark or semantic label.
    """
    if degraded.shape != target.shape or target.ndim != 4 or target.shape[1] != 3:
        raise ValueError('Need matching BCHW RGB images')
    if task_id not in (1, 3) or dilation < 1 or dilation % 2 != 1:
        raise ValueError('Only sigma25/rain and positive odd dilation supported')
    dy, dx = torch.gradient(target.mean(1), dim=(-2, -1))
    energy = (dy.square() + dx.square()).sqrt()
    edge = energy > torch.quantile(energy.flatten(1), .75, dim=1)[:, None, None]
    if task_id == 3:
        residual = (degraded - target).abs().amax(1, keepdim=True)
        near = F.avg_pool2d((residual <= 2/255.).float(), 3, 1, 1) >= 1.
        edge = edge & near[:, 0]
    return F.max_pool2d(edge[:, None].float(), dilation, 1, dilation//2).detach()


def mixture_map(protection, size, mode, beta=.25):
    if mode not in MODES or not np.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError('Unknown mode or invalid beta')
    if (protection.ndim != 4 or protection.shape[1] != 1 or
            not torch.isfinite(protection).all() or protection.min() < 0 or protection.max() > 1):
        raise ValueError('Protection must be finite Bx1xHxW in [0,1]')
    local = beta * (1 - F.adaptive_avg_pool2d(protection, size))
    if mode == 'native':
        return torch.zeros_like(local)
    if mode == 'fixed':
        return torch.full_like(local, beta)
    if mode == 'protected':
        return local
    if mode == 'matched_constant':
        return local.mean((-2, -1), keepdim=True).expand_as(local)
    if mode in ('shift_a', 'shift_b'):
        h, w = size
        offsets = (max(1, h//2), max(1, w//3)) if mode == 'shift_a' else (max(1, h//3), max(1, 2*w//3))
        return local.roll(offsets, (-2, -1))
    # Permute AFTER pooling, preserving the exact feature-resolution histogram.
    generator = torch.Generator(device='cpu').manual_seed(731)
    order = torch.randperm(size[0]*size[1], generator=generator).to(local.device)
    return local.flatten(2)[:, :, order].reshape_as(local)


@contextmanager
def spatial_intervention(model, protection, mode, beta=.25):
    if model.training or mode not in MODES:
        raise ValueError('Require eval() and a known mode')
    stats = []
    module = model.get_submodule('fre3.channel_cross_agg')
    def replace(attention, inputs, native):
        weights = mixture_map(protection, native.shape[-2:], mode, beta).to(native)
        if weights.shape[0] != native.shape[0]:
            raise ValueError('Protection batch mismatch')
        stats.append(dict(beta_mean=float(weights.mean()), beta_min=float(weights.min()),
                          beta_max=float(weights.max()), beta_std=float(weights.std(unbiased=False))))
        if mode == 'native' or beta == 0:
            return native
        _, value = attention.kv_dwconv(attention.kv(inputs[1])).chunk(2, 1)
        b, c, h, w = value.shape
        value = value.reshape(b, attention.num_head, c//attention.num_head, h*w)
        uniform = value.mean(-2, keepdim=True).expand_as(value).reshape(b, c, h, w)
        alternative = attention.project_out(uniform)
        return native + weights * (alternative - native)
    handle = module.register_forward_hook(replace)
    try:
        yield stats
        if len(stats) != 1:
            raise RuntimeError('Expected exactly one terminal attention invocation')
    finally:
        handle.remove()


def report(rows, bootstrap):
    grouped = defaultdict(dict)
    for row in rows:
        group = grouped[row['task'], row['sample']]
        if row['intervention'] in group:
            raise ValueError('Duplicate sample/condition')
        group[row['intervention']] = row
    summaries, comparisons = [], []
    for task in sorted({k[0] for k in grouped}):
        groups = [g for (t, _), g in grouped.items() if t == task]
        for group in groups:
            if set(group) != set(MODES):
                raise ValueError('Incomplete sample')
        structure = 'region_near_clean_structure_mse' if task == 'derain' else 'region_texture_gradient_mse'
        residual = 'region_rain_affected_mse' if task == 'derain' else 'region_flat_mse'
        scenes = [g['native']['scene'] for g in groups]
        for mode in MODES:
            selected = [g[mode] for g in groups]
            joint = sum(g[mode]['psnr'] > g['native']['psnr'] + 1e-6 and
                        g[mode][structure] < g['native'][structure] and
                        g[mode][residual] < g['native'][residual] for g in groups
                        if structure in g[mode] and residual in g[mode])
            changes = {}
            for key in (structure, residual, 'region_texture_mse', 'region_texture_gradient_mse'):
                valid = [g for g in groups if g['native'].get(key, 0) > 0 and key in g[mode]]
                changes[key] = dict(valid_images=len(valid),
                    mean_per_image_change_pct=float(np.mean([100*(g[mode][key]/g['native'][key]-1) for g in valid])) if valid else None,
                    mean_absolute_delta=float(np.mean([g[mode][key]-g['native'][key] for g in valid])) if valid else None)
            summaries.append(dict(task=task, mode=mode, images=len(groups),
                psnr=float(np.mean([r['psnr'] for r in selected])),
                ssim=float(np.mean([r['ssim'] for r in selected])),
                delta_psnr=robust_stats([r['delta_psnr'] for r in selected], scenes, bootstrap),
                delta_ssim=float(np.mean([r['delta_ssim'] for r in selected])),
                joint_psnr_structure_residual_improvement_images=joint,
                mean_beta=float(np.mean([r['beta_mean'] for r in selected])), regions=changes))
        for control in ('native', 'fixed', 'matched_constant', 'shift_a', 'shift_b', 'permuted'):
            comparisons.append(dict(task=task, proposal='protected', control=control,
                psnr_difference=robust_stats([g['protected']['psnr']-g[control]['psnr'] for g in groups], scenes, bootstrap),
                structure_delta=float(np.mean([g['protected'][structure]-g[control][structure] for g in groups if structure in g['protected']])),
                residual_delta=float(np.mean([g['protected'][residual]-g[control][residual] for g in groups if residual in g['protected']]))))
    return dict(configurations=summaries, paired_controls=comparisons, limitations=[
        'GT-assisted map, not deployable blind recovery or a theoretical upper bound.',
        'GT proxy partly shares evaluation masks; exploratory and selection-biased.',
        'Noise map protects GT texture, rain map protects near-clean structure; neither is a semantic degradation classifier.',
        'Only fre3, fixed beta=.25 and predeclared 9-input-pixel dilation; not a search over fitted gates.',
        'All prior 40 samples retained; repeated exploratory validation, uncorrected scene-bootstrap CIs.',
        'Constant controls preserve per-image average beta; shifted/permuted maps preserve feature-resolution histogram.',
    ])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'experiment_results/relation_mechanism_audit/afem26-center-v3')
    p.add_argument('--output', type=Path, default=ROOT/'experiment_results/spatial_calibration_audit/afem26-v1')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--bootstrap', type=int, default=5000)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p


@torch.inference_mode()
def run(args):
    if args.bootstrap < 0:
        raise ValueError('Invalid bootstrap count')
    if args.dry_run:
        print(dict(input=str(args.input), output=str(args.output), modes=MODES, no_training=True))
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.output.parent/('.'+args.output.name+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(args)


def _run(args):
    from evaluate_experiment import clean_state_dict
    from experiments.adair_skip_matching.runtime import inspect_source, load_payload, source_digest
    from experiments.bottleneck_afem.model import AdaIR
    from experiments.multiscale_tksa.data import FiveTaskDataset
    from experiments.star_encoder.data import dataset_args
    from experiments.star_encoder.runtime import training_data_digest
    from utils.dataset_utils import TASK_NAMES
    previous = json.loads((args.input/'settings.json').read_text())
    previous_done = json.loads((args.input/'audit_complete.json').read_text())
    previous_rows = json.loads((args.input/'site_records.json').read_text())
    prior = json.loads((Path(previous['input'])/'settings.json').read_text())
    if (previous_done['fingerprint'] != previous['fingerprint'] or
            previous_rows['fingerprint'] != previous['fingerprint'] or
            previous_done['samples'] != len(prior['samples']) or
            len(set(previous_rows['completed'])) != len(prior['samples'])):
        raise ValueError('Need completed matching prior audit')
    if file_digest(ROOT/'experiments/relation_mechanism_audit.py') != previous['audit_sha256']:
        raise RuntimeError('Prior diagnostic implementation changed')
    source_prior = json.loads((Path(prior['source_audit'])/'settings.json').read_text())
    _, _, digest = inspect_source(Path(prior['checkpoint']))
    if (digest != prior['checkpoint_sha256'] or source_digest() != prior['source_digest'] or
            training_data_digest() != source_prior['training_data_sha256']):
        raise RuntimeError('Source checkpoint/code/data changed')
    settings = dict(version=1, input=str(args.input.resolve()), input_fingerprint=previous['fingerprint'],
        input_records_sha256=file_digest(args.input/'site_records.json'), audit_sha256=file_digest(__file__),
        checkpoint=prior['checkpoint'], checkpoint_sha256=digest, seed=prior['seed'], patch_size=prior['patch_size'],
        modes=MODES, beta=.25, protection_dilation=9, target='fre3.channel_cross_agg',
        device=args.device, bootstrap=args.bootstrap, no_training=True, diagnostic_only=True,
        gt_assisted_modes=[m for m in MODES if m not in ('native', 'fixed')])
    # JSON canonical form (tuples become lists) for exact resume comparisons.
    settings = json.loads(json.dumps(settings))
    settings['fingerprint'] = protocol_digest(settings)
    settings_path = args.output/'settings.json'
    if args.output.exists():
        if not args.resume or not settings_path.is_file() or json.loads(settings_path.read_text()) != settings:
            raise RuntimeError('Existing output differs; choose fresh output or unchanged --resume')
    else:
        args.output.mkdir(parents=True)
        atomic_json(settings_path, settings)
    if args.device == 'cuda':
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    seed = prior['seed']
    torch.set_num_threads(2); torch.manual_seed(seed); random.seed(seed); np.random.seed(seed % 2**32)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    data = FiveTaskDataset(dataset_args(dict(seed=seed, source_epoch=0), 'validation', prior['patch_size']))
    indices = select_prior_samples(data, prior, ['denoise_25', 'derain'], 0)
    native_rows = {(r['task'], r['image']): r for r in previous_rows['probe_records'] if r['intervention'] == 'native'}
    fixed_rows = {(r['task'], r['image']): r for r in previous_rows['probe_records'] if r['intervention'] == 'fre3__uniform_mix0.25'}
    source_rows = json.loads((Path(prior['source_audit'])/'records.json').read_text())['records']
    pixels = {(r['task'], r['image']): r['pixels_sha256'] for r in source_rows if r['intervention'] == 'native'}
    net = AdaIR(configuration='bottleneck_afem_rfem_afem').eval().requires_grad_(False)
    net.load_state_dict(clean_state_dict(load_payload(prior['checkpoint'])), strict=True); net.to(args.device)
    path = args.output/'records.json'
    stored = json.loads(path.read_text()) if path.exists() else dict(fingerprint=settings['fingerprint'], records=[], completed=[])
    rows, completed = stored['records'], set(stored['completed'])
    if stored['fingerprint'] != settings['fingerprint'] or len(completed) != len(stored['completed']) or not completed.issubset(indices):
        raise RuntimeError('Saved record state mismatch')
    if any(r['sample'] not in completed for r in rows):
        raise ValueError('Uncommitted saved rows')
    for index in completed:
        if sorted(r['intervention'] for r in rows if r['sample'] == index) != sorted(MODES):
            raise ValueError('Partial/duplicate sample')
    for position, index in enumerate(indices):
        if index in completed:
            continue
        sample = data.sample_ids[index]; task_id = sample['de_type']; task = TASK_NAMES[task_id]
        image = str(sample['clean_id']); reference = native_rows[task, image]
        _, x, y = data[index]; x, y = x[None].to(args.device), y[None].to(args.device)
        pixel_hash = hashlib.sha256(x.cpu().numpy().tobytes()+y.cpu().numpy().tobytes()).hexdigest()
        if pixel_hash != pixels[task, image]:
            raise RuntimeError('Input/crop/noise changed')
        native = net(x).float(); baseline = metrics(x, y, native)
        if abs(baseline['psnr'] - reference['psnr']) > 2e-4:
            raise RuntimeError('Native output changed')
        baseline.update({'region_'+key: total/count for key, (total, count) in region_errors(native.clamp(0, 1), y, x, task_id).items()})
        protect = protection_map(x, y, task_id, 9)
        prefix = dict(carrier='AFEM_source', task=task, task_id=task_id, sample=index,
                      scene=reference['scene'], image=image, pixels_sha256=pixel_hash)
        current = []
        for mode in MODES:
            with spatial_intervention(net, protect, mode) as diagnostics:
                changed = net(x).float()
            condition = dict(name=mode, family='spatial_channel_calibration', mode=mode)
            row = record(prefix, condition, x, y, changed, native, baseline)
            row.update(diagnostics[0], protection_fraction=float(protect.mean()),
                       gt_assisted=mode not in ('native', 'fixed'))
            if mode == 'fixed' and abs(row['psnr']-fixed_rows[task, image]['psnr']) > 2e-4:
                raise RuntimeError('Fixed uniform mix differs from prior audit')
            current.append(row)
            # Fixed first two examples per task only; never select by gains.
            if sum(1 for j in indices[:position] if data.sample_ids[j]['de_type'] == task_id) < 2:
                directory = args.output/'images'/task/str(index)
                directory.mkdir(parents=True, exist_ok=True)
                save_image(directory/(mode+'.png'), changed)
                if mode == 'native':
                    save_image(directory/'input.png', x); save_image(directory/'gt.png', y)
                    save_image(directory/'gt_protection_proxy.png', protect.expand(-1, 3, -1, -1))
        means = {r['intervention']: r['beta_mean'] for r in current}
        if any(abs(means[m]-means['protected']) > 1e-7 for m in MODES if m not in ('native', 'fixed')):
            raise RuntimeError('Matched control beta mass mismatch')
        rows.extend(current); completed.add(index)
        atomic_json(path, dict(fingerprint=settings['fingerprint'], records=rows, completed=sorted(completed)))
        print(f'Spatial calibration {position+1}/{len(indices)} {task} protection={float(protect.mean()):.3f}', flush=True)
    write_csv(args.output/'per_image_metrics.csv', rows)
    atomic_json(args.output/'report.json', report(rows, args.bootstrap))
    atomic_json(args.output/'audit_complete.json', dict(fingerprint=settings['fingerprint'], samples=len(completed),
        conditions=len(MODES), no_training=True, diagnostic_only=True))
    print('Diagnostic completed: '+str(args.output), flush=True)


if __name__ == '__main__':
    run(parser().parse_args())
