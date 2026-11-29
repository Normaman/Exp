"""Frozen AFEM relation-source diagnostics, NOT a trained restoration method.

Channel probes transplant projected Q/K from a clean-image forward while
retaining the CURRENT degraded-path V. Spatial probes reaggregate the current
pretrained CA output, using either current or GT-assisted matching descriptors.
They are untrained probes, not a deployable method or a theoretical upper bound.
No training package, checkpoint, or historical study fingerprint is modified.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.frequency_interaction_audit import (
    rms, save_image, select_indices, summary_rows, write_csv,
)
from experiments.stage_structure_audit import metrics
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / ('experiment_checkpoints/'
    'bottleneck-afem-high-lr-20ep-v1-rfem_afem-plus20-seed20261013/'
    'best-balanced-025-0.2854.ckpt')
CHANNEL_MODES = ('clean_q', 'clean_k', 'clean_qk', 'clean_qk_shuffle', 'uniform')
SPATIAL_MODES = ('native', 'clean', 'clean_shuffle', 'uniform')


def conditions(scales, families):
    result = [dict(name='native', family='native', mode='native', targets=[])]
    for family in families:
        modes = CHANNEL_MODES if family == 'channel' else SPATIAL_MODES
        for scale in scales:
            result.extend(dict(name=f'{scale}__{family}_{mode}', family=family,
                               mode=mode, targets=[scale]) for mode in modes)
        if len(scales) > 1:
            mode = 'clean_qk' if family == 'channel' else 'clean'
            result.append(dict(name='both__'+family+'_'+mode, family=family,
                               mode=mode, targets=list(scales)))
    return result


def _shift(x):
    return x.roll((max(1, x.shape[-2]//2), max(1, x.shape[-1]//3)), (-2, -1))


@contextmanager
def capture_relations(model, scales):
    """Capture projected Q/K only. Never retain clean V or clean CA outputs."""
    if model.training:
        raise ValueError('Frozen audit requires eval()')
    handles, cache = [], {}
    try:
        for scale in scales:
            attention = getattr(model, scale).channel_cross_agg
            cache[scale] = {}
            def q_hook(module, inputs, output, scale=scale):
                cache[scale]['q'] = output.detach().clone()
            def kv_hook(module, inputs, output, scale=scale):
                cache[scale]['k'] = output.chunk(2, 1)[0].detach().clone()
            handles.append(attention.q_dwconv.register_forward_hook(q_hook))
            handles.append(attention.kv_dwconv.register_forward_hook(kv_hook))
        yield cache
        if any(set(entry) != {'q', 'k'} for entry in cache.values()):
            raise RuntimeError('Not all requested relation sites executed')
    finally:
        for handle in reversed(handles):
            handle.remove()


def channel_payload(attention, q, k, v, uniform=False):
    b, c, h, w = v.shape
    heads = attention.num_head
    split = lambda t: t.reshape(b, heads, c//heads, h*w)
    q, k, value = map(split, (q, k, v))
    q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
    weights = (q @ k.transpose(-2, -1)) * attention.temperature.float()
    weights = torch.zeros_like(weights).softmax(-1) if uniform else weights.softmax(-1)
    return attention.project_out((weights.to(value.dtype) @ value).reshape(b, c, h, w))


def spatial_aggregate(value, descriptor, window=5, temperature=.1, uniform=False):
    """Local spatial attention. Values ALWAYS come from the degraded path.

    A fixed cosine descriptor includes local feature context. It is an untrained
    diagnostic matcher, not claimed to identify clean structure. Invalid padded
    neighbours are excluded and the self candidate is always available.
    Offset accumulation avoids a B*C*K*H*W value-unfold allocation.
    """
    if window < 3 or window % 2 != 1 or temperature <= 0:
        raise ValueError('Use odd window>=3 and positive temperature')
    if value.shape != descriptor.shape or value.ndim != 4:
        raise ValueError('Descriptor/value shapes must agree')
    b, _, h, w = value.shape
    radius = window//2
    descriptor = descriptor.float()
    descriptor = F.normalize(F.avg_pool2d(F.pad(descriptor, (1,1,1,1), mode='replicate'), 3, 1), dim=1)
    padded = F.pad(descriptor, (radius,)*4)
    valid = F.pad(torch.ones((1,1,h,w), device=value.device, dtype=torch.bool), (radius,)*4)
    scores, offsets = [], []
    for dy in range(window):
        for dx in range(window):
            neighbour = padded[:, :, dy:dy+h, dx:dx+w]
            score = (descriptor*neighbour).sum(1, keepdim=True)/temperature
            if uniform:
                score = torch.zeros_like(score)
            scores.append(score.masked_fill(~valid[:, :, dy:dy+h, dx:dx+w], -torch.inf))
            offsets.append((dy, dx))
    weights = torch.cat(scores, 1).softmax(1)
    padded_value = F.pad(value, (radius,)*4)
    result = torch.zeros_like(value)
    for index, (dy, dx) in enumerate(offsets):
        result.add_(padded_value[:, :, dy:dy+h, dx:dx+w] * weights[:, index:index+1].to(value.dtype))
    center = window*window//2
    return result, dict(mean_self_weight=float(weights[:, center].mean()),
        mean_entropy=float(-(weights*weights.clamp_min(1e-30).log()).sum(1).mean()))


@contextmanager
def intervention(model, condition, clean_cache, window=5, mix=.25, temperature=.1):
    """Temporary output hooks recompute SAME trained CA with altered relations.

    The spatial branch only mixes the native CA output with an aggregation of
    that SAME output. Clean values cannot enter either branch through the API.
    """
    if model.training or not 0 < mix <= 1:
        raise ValueError('Require eval() and mix in (0,1]')
    handles, diagnostics = [], []
    try:
        for scale in condition['targets']:
            attention = getattr(model, scale).channel_cross_agg
            def replace(module, inputs, native, scale=scale):
                current, aggregate = inputs
                q = module.q_dwconv(module.q(current))
                k, v = module.kv_dwconv(module.kv(aggregate)).chunk(2, 1)
                mode, family = condition['mode'], condition['family']
                if family == 'channel':
                    cq, ck = clean_cache[scale]['q'], clean_cache[scale]['k']
                    if cq.shape != q.shape or ck.shape != k.shape:
                        raise ValueError('Clean and native relation coordinates must align')
                    if mode == 'clean_qk_shuffle':
                        # Shift ONLY K: shifting Q and K identically leaves
                        # channel correlations unchanged (spatial permutation).
                        q, k = cq, _shift(ck)
                    else:
                        if mode in ('clean_q', 'clean_qk'):
                            q = cq
                        if mode in ('clean_k', 'clean_qk'):
                            k = ck
                    changed = channel_payload(module, q, k, v, uniform=mode=='uniform')
                elif family == 'spatial':
                    descriptor = clean_cache[scale]['q'] if mode.startswith('clean') else q
                    if mode == 'clean_shuffle':
                        descriptor = _shift(descriptor)
                    aggregated, stats = spatial_aggregate(native, descriptor, window, temperature, mode=='uniform')
                    changed = native + mix*(aggregated-native)
                    diagnostics.append(dict(scale=scale, **stats))
                else:
                    raise ValueError('Unknown intervention family')
                return changed
            handles.append(attention.register_forward_hook(replace))
        yield diagnostics
    finally:
        for handle in reversed(handles):
            handle.remove()


def record(prefix, condition, x, y, prediction, native, baseline):
    if not torch.isfinite(prediction).all():
        raise RuntimeError('Nonfinite prediction: '+condition['name'])
    values = metrics(x, y, prediction)
    # Fixed GT/input masks across ALL conditions; these are error proxies,
    # not semantic labels or a proof that a particular module deleted texture.
    from experiments.invariant_encoder.metrics import region_errors
    for key, (total, count) in region_errors(prediction.clamp(0,1), y, x, prefix['task_id']).items():
        values['region_'+key] = total/count
    row = dict(**prefix, intervention=condition['name'], family=condition['family'],
        gt_assisted='clean' in condition['mode'], **values,
        delta_psnr=values['psnr']-baseline['psnr'], delta_ssim=values['ssim']-baseline['ssim'],
        output_change_rms=float(rms(prediction-native)))
    for key, value in values.items():
        if key not in ('psnr', 'ssim') and value is not None and baseline.get(key) is not None:
            row['delta_'+key] = value-baseline[key]
    return row


def summarize(rows, bootstrap):
    result = summary_rows(rows, bootstrap)
    for item in result:
        group = [r for r in rows if all(r[k] == item[k] for k in ('carrier','task','intervention'))]
        for key in ('ssim','delta_ssim','delta_region_near_clean_structure_mse',
                    'delta_region_rain_affected_mse','delta_region_texture_mse'):
            values = [r[key] for r in group if r.get(key) is not None]
            item[key] = sum(values)/len(values) if values else None
    return result


def paired_contrasts(rows, bootstrap):
    """Compare relation sources with the SAME aggregation rule and mixture."""
    by_sample = {}
    for row in rows:
        by_sample.setdefault((row['carrier'],row['task'],row['sample']),{})[row['intervention']] = row
    contrasts = []
    for group in by_sample.values():
        for name,clean in group.items():
            if name.endswith('__spatial_clean'):
                prefix, other_modes = name.removesuffix('clean'), ('native','uniform','clean_shuffle')
                family, label = 'spatial', 'clean'
            elif name.endswith('__channel_clean_qk'):
                prefix, other_modes = name.removesuffix('clean_qk'), ('uniform','clean_qk_shuffle')
                family, label = 'channel', 'clean_qk'
            else:
                continue
            for mode in other_modes:
                other = group.get(prefix+mode)
                if other is None:
                    continue
                item = dict(clean,intervention=prefix+label+'_MINUS_'+mode,family=family,
                            delta_psnr=clean['delta_psnr']-other['delta_psnr'])
                for key in clean:
                    if key.startswith('delta_') and key!='delta_psnr':
                        item[key] = (clean[key]-other[key]
                                     if clean[key] is not None and other.get(key) is not None else None)
                contrasts.append(item)
    return summarize(contrasts,bootstrap)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=DEFAULT_SOURCE)
    p.add_argument('--output', type=Path, default=ROOT/'experiment_results/relation_source_audit/afem26-v1')
    p.add_argument('--tasks', nargs='+', choices=('denoise_25','derain','dehaze','deblur','enhance'),
                   default=['denoise_25','derain'])
    p.add_argument('--scales', nargs='+', choices=('fre1','fre2','fre3'), default=['fre2','fre3'])
    p.add_argument('--families', nargs='+', choices=('channel','spatial'), default=['channel','spatial'])
    p.add_argument('--max-per-task', type=int, default=20)
    p.add_argument('--patch-size', type=int, default=192)
    p.add_argument('--seed', type=int, default=20261013)
    p.add_argument('--window', type=int, default=5)
    p.add_argument('--mix', type=float, default=.25)
    p.add_argument('--temperature', type=float, default=.1)
    p.add_argument('--bootstrap', type=int, default=500)
    p.add_argument('--save-images-per-task', type=int, default=2)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p


@torch.inference_mode()
def run(args):
    if args.dry_run:
        return _run(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with (args.output.parent/('.'+args.output.name+'.lock')).open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('This audit output already has a running writer; no process stopped') from error
        return _run(args)


def _run(args):
    if (args.patch_size < 32 or args.patch_size % 16 or args.max_per_task < 0 or
        args.threads < 1 or args.bootstrap < 0 or args.save_images_per_task < 0 or
        args.window < 3 or args.window % 2 != 1 or not 0 < args.mix <= 1 or
        not math.isfinite(args.temperature) or args.temperature <= 0):
        raise ValueError('Invalid crop, sampling, local-attention, or report settings')
    for key in ('tasks','scales','families'):
        if len(set(getattr(args,key))) != len(getattr(args,key)):
            raise ValueError('Duplicate '+key)
    modes = conditions(args.scales, args.families)
    if args.dry_run:
        print(json.dumps(dict(checkpoint=str(args.ckpt), output=str(args.output),
            tasks=args.tasks, conditions=modes, no_training=True), indent=2))
        return
    if args.output.exists() and not args.resume:
        raise FileExistsError('Existing audit: use --resume with IDENTICAL settings or choose a new output')
    from evaluate_experiment import clean_state_dict
    from experiments.adair_skip_matching.runtime import inspect_source, load_payload, source_digest
    from experiments.bottleneck_afem.model import AdaIR
    from experiments.multiscale_tksa.data import FiveTaskDataset
    from experiments.star_encoder.data import dataset_args
    from experiments.star_encoder.runtime import training_data_digest
    from utils.dataset_utils import TASK_NAMES, validation_group_key
    if args.device == 'cuda':
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32)); random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg, epoch, digest = inspect_source(args.ckpt)
    if cfg['seed'] != args.seed:
        raise ValueError('Use the source seed to preserve its scene-held-out validation split')
    data = FiveTaskDataset(dataset_args(dict(seed=args.seed, source_epoch=0), 'validation', args.patch_size))
    reverse = {name:i for i,name in TASK_NAMES.items()}
    indices = select_indices(data.sample_ids, [reverse[t] for t in args.tasks], args.max_per_task, args.seed)
    if not indices:
        raise ValueError('Empty validation selection')
    helpers = ['experiments/frequency_interaction_audit.py','experiments/stage_structure_audit.py',
               'experiments/invariant_encoder/metrics.py']
    settings = dict(version=1, checkpoint=str(args.ckpt.resolve()), checkpoint_sha256=digest,
        source_epoch=epoch, source_digest=source_digest(), audit_sha256=file_digest(__file__),
        training_data_sha256=training_data_digest(),
        helper_sha256=protocol_digest([(p,file_digest(ROOT/p)) for p in helpers]),
        no_training=True, diagnostic_only=True, precision='FP32_no_TF32',
        split='Existing scene-held-out validation; exploratory, NOT standard test',
        tasks=args.tasks, scales=args.scales, families=args.families, conditions=modes,
        seed=args.seed, patch_size=args.patch_size, device=args.device, window=args.window,
        mix=args.mix, temperature=args.temperature, bootstrap=args.bootstrap,
        save_images_per_task=args.save_images_per_task,
        samples=[dict(index=i, **data.sample_ids[i]) for i in indices],
        limitations=['Clean descriptors use GT: NOT deployable or theoretical upper bounds',
            'Clean forward changes feature distribution; a negative result does not rule out learned relations',
            'Each site retains its CURRENT degraded-path values; joint interventions may change downstream values indirectly',
            'Spatial probes are UNTRAINED fixed-descriptor aggregation, not a fair trained architecture comparison',
            'Channel shuffle shifts only K; shifting both Q/K identically would not change channel relations',
            'Matching may preserve rain as well as structure: compare structure AND degradation-residual proxies',
            'Exploratory comparisons, uncorrected scene-bootstrap CIs; fixed crops do not establish full-image behavior'])
    settings['fingerprint'] = protocol_digest(settings)
    settings_path = args.output/'settings.json'
    if args.output.exists():
        if not settings_path.is_file() or json.loads(settings_path.read_text()) != settings:
            raise RuntimeError('Audit settings/code/checkpoint changed; use a new output')
    else:
        args.output.mkdir(parents=True)
        atomic_json(settings_path, settings)
    records_path = args.output/'records.json'
    stored = (json.loads(records_path.read_text()) if records_path.exists() else
              dict(records=[],completed=[],fingerprint=settings['fingerprint']))
    if stored.get('fingerprint') != settings['fingerprint']:
        raise RuntimeError('Saved records do not match the audit fingerprint')
    rows, completed = stored['records'], set(stored['completed'])
    if not completed.issubset(indices) or len(completed)!=len(stored['completed']):
        raise RuntimeError('Unexpected or duplicate saved samples')
    for index in completed:
        saved = [r['intervention'] for r in rows if r['sample']==index]
        if sorted(saved)!=sorted(m['name'] for m in modes):
            raise RuntimeError('Partial/duplicate saved sample; refusing to silently mix results')
    if any(r['sample'] not in completed for r in rows):
        raise RuntimeError('Uncommitted saved records')
    model = AdaIR(configuration='bottleneck_afem_rfem_afem').eval().requires_grad_(False)
    model.load_state_dict(clean_state_dict(load_payload(args.ckpt)), strict=True)
    model.to(args.device)
    counts, started = {}, time.monotonic()
    for position, index in enumerate(indices):
        sample = data.sample_ids[index]
        task = TASK_NAMES[sample['de_type']]
        save = counts.get(task, 0) < args.save_images_per_task
        counts[task] = counts.get(task, 0)+1
        if index in completed:
            continue
        _, x, y = data[index]
        x, y = x[None].to(args.device), y[None].to(args.device)
        with capture_relations(model, args.scales) as clean_cache:
            model(y)  # The returned clean-image output is deliberately discarded.
        native = model(x).float()
        baseline = metrics(x, y, native)
        from experiments.invariant_encoder.metrics import region_errors
        baseline.update({'region_'+k:total/count for k,(total,count) in
                         region_errors(native.clamp(0,1),y,x,sample['de_type']).items()})
        scene = ('denoise' if sample['de_type'] < 3 else task)+':'+validation_group_key(sample)
        pixels = hashlib.sha256(x.cpu().numpy().tobytes()+y.cpu().numpy().tobytes()).hexdigest()
        prefix = dict(carrier='AFEM_source', sample=index, task=task, task_id=sample['de_type'],
                      scene=scene, image=str(sample['clean_id']), pixels_sha256=pixels)
        folder = args.output/'images'/task/str(index)
        if save:
            save_image(folder/'input.png', x); save_image(folder/'GT_DIAGNOSTIC_ONLY.png', y)
        sample_rows = []
        for condition in modes:
            if condition['family'] == 'native':
                prediction, diagnostics = native, []
            else:
                with intervention(model, condition, clean_cache, args.window, args.mix, args.temperature) as diagnostics:
                    prediction = model(x).float()
            row = record(prefix, condition, x, y, prediction, native, baseline)
            row['relation_diagnostics'] = json.dumps(diagnostics, sort_keys=True)
            sample_rows.append(row)
            if save:
                save_image(folder/(condition['name']+'.png'), prediction)
        rows.extend(sample_rows); completed.add(index)
        atomic_json(records_path, dict(records=rows,completed=sorted(completed),fingerprint=settings['fingerprint']))
        write_csv(args.output/'per_image_metrics.csv', rows)
        summary = summarize(rows, args.bootstrap)
        write_csv(args.output/'summary_metrics.csv', summary)
        write_csv(args.output/'paired_contrasts.csv', paired_contrasts(rows,args.bootstrap))
        atomic_json(args.output/'progress.json', dict(completed=len(completed), total=len(indices),
            last_task=task, elapsed_this_session_seconds=time.monotonic()-started))
        print(f'Relation audit {position+1}/{len(indices)} {task}: '+json.dumps(
            {r['intervention']:round(r['delta_psnr'],5) for r in sample_rows}), flush=True)
    summary = summarize(rows, args.bootstrap)
    write_csv(args.output/'per_image_metrics.csv', rows)
    write_csv(args.output/'summary_metrics.csv', summary)
    write_csv(args.output/'paired_contrasts.csv', paired_contrasts(rows,args.bootstrap))
    atomic_json(args.output/'audit_complete.json', dict(fingerprint=settings['fingerprint'],
        samples=len(completed), conditions=len(modes), no_training=True, diagnostic_only=True))
    print('Completed diagnostic ONLY: '+str(args.output/'summary_metrics.csv'), flush=True)


if __name__ == '__main__':
    run(parser().parse_args())
