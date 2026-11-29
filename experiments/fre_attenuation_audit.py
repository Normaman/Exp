"""Seven-config, frozen-weight Fre sensitivity audit on training-side holdout.

Whole-image FP32 inference only. Masks and illustrative ROIs use input/GT,
never model outputs. Interventions are sensitivity tests, NOT trained ablations.
Existing training packages/configurations/checkpoints are not modified.
"""
import argparse
from contextlib import contextmanager
import csv
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from evaluate_experiment import clean_state_dict
from experiments.frequency_loss.runtime import DEFAULT_SOURCE
from experiments.star_encoder.data import FullValidationDataset, dataset_args, select_indices
from experiments.star_encoder.validation import fp32_evaluation, tensor_metrics
from experiments.star_encoder_transfer.model import AdaIR
from utils.dataset_utils import TASK_NAMES, validation_group_key
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [('native', None, 1.)] + [
    (f'{scale}_alpha{alpha:g}', scale, alpha)
    for scale in ('fre1', 'fre2', 'fre3') for alpha in (.75, .5)]
REGIONS = ('texture', 'flat', 'near_clean_structure', 'rain_affected')


@contextmanager
def attenuate(model, scale, alpha):
    """Fre takes (RGB guide, decoder feature); interpolate against SECOND arg."""
    if model.training or scale not in ('fre1', 'fre2', 'fre3') or not 0 <= alpha <= 1:
        raise ValueError('Expected eval model, Fre scale and alpha in [0,1]')
    def hook(module, inputs, output):
        feature = inputs[1]
        if feature.shape != output.shape:
            raise ValueError('Fre output and decoder-feature shapes differ')
        # Preserve the original path bit-for-bit for the identity check.
        return output if alpha == 1 else feature + alpha * (output - feature)
    handle = getattr(model, scale).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def gray_gradient(image):
    # Fixed RGB arithmetic mean, same descriptor for input, GT and prediction.
    return torch.stack(torch.gradient(image.mean(1), dim=(-2, -1)), 1)


def masks_for(image, target, task):
    energy = gray_gradient(target).square().sum(1).sqrt()
    lo, hi = torch.quantile(energy.flatten(), energy.new_tensor([.25, .75]))
    masks = dict(texture=energy > hi, flat=energy <= lo)
    if task == 3:
        residual = (image - target).abs().amax(1)
        # All 3x3 neighbours must be near-clean; padded boundaries excluded.
        near = F.avg_pool2d((residual <= 2/255.)[:, None].float(), 3, 1, 1)[:, 0] >= 1.
        masks.update(near_clean_structure=masks['texture'] & near,
                     rain_affected=residual > 4/255.)
    return masks


def masked_mean(value, mask):
    return float(value[mask].mean()) if bool(mask.any()) else None


def diagnostics(prediction, image, target, masks):
    # Match reported benchmark convention: RGB FP32, clamp only final output.
    pred = prediction.float().clamp(0, 1)
    error = (pred - target).square().mean(1)
    gradient = gray_gradient(pred)
    target_gradient = gray_gradient(target)
    descriptor_error = (gradient - target_gradient).abs().mean(1)
    gradient_error = (gradient - target_gradient).square().mean(1)
    values = {}
    for region in REGIONS:
        mask = masks.get(region)
        values[f'{region}_pixels'] = int(mask.sum()) if mask is not None else 0
        values[f'{region}_fraction'] = float(mask.float().mean()) if mask is not None else 0.
        for suffix, field in (('mse', error), ('gradient_l1', descriptor_error), ('gradient_mse', gradient_error)):
            values[f'{region}_{suffix}'] = masked_mean(field, mask) if mask is not None else None
    # Projection onto known input corruption: a proxy, not semantic rain/noise.
    residual = image - target
    denominator = residual.square().sum().clamp_min(1e-12)
    values['degradation_aligned_coefficient'] = float(((pred - target) * residual).sum()/denominator)
    return values


def fixed_roi(mask, side=96):
    """Choose a fixed grid ROI by GT/input mask coverage, before inference."""
    h, w = mask.shape[-2:]
    rh, rw = min(side, h), min(side, w)
    ys = sorted(set(range(0, max(1, h-rh+1), max(1, rh//2))) | {h-rh})
    xs = sorted(set(range(0, max(1, w-rw+1), max(1, rw//2))) | {w-rw})
    candidates = [(int(mask[..., y:y+rh, x:x+rw].sum()), y, x) for y in ys for x in xs]
    _, top, left = max(candidates, key=lambda item: (item[0], -item[1], -item[2]))
    return (left, top, left+rw, top+rh)


def save_rgb(path, tensor, roi=None):
    data = tensor.detach().float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    if roi is not None:
        x0, y0, x1, y1 = roi
        data = data[y0:y1, x0:x1]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(data*255).astype(np.uint8)).save(path)


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def summarize(rows, seed=20261013):
    output = []
    metric_keys = ('psnr', 'ssim', 'flat_mse', 'texture_gradient_l1',
                   'near_clean_structure_gradient_l1', 'near_clean_structure_mse', 'rain_affected_mse')
    for task in sorted({r['task'] for r in rows}):
        for name, _, _ in CONFIGS:
            selected = [r for r in rows if r['task'] == task and r['configuration'] == name]
            if not selected:
                continue
            entry = dict(task=task, configuration=name, images=len(selected),
                         independent_scenes=len({r['scene'] for r in selected}))
            for metric in metric_keys:
                valid = [r for r in selected if r.get(metric) is not None]
                entry[metric] = float(np.mean([r[metric] for r in valid])) if valid else None
                entry[f'valid_{metric}'] = len(valid)
                for reference in ('native', 'input'):
                    key = f'delta_{reference}_{metric}'
                    values = [r[key] for r in valid if r.get(key) is not None]
                    entry[key] = float(np.mean(values)) if values else None
            # Scene-bootstrap paired PSNR delta; exploratory, no multiplicity correction.
            scenes = sorted({r['scene'] for r in selected})
            deltas = np.array([np.mean([r['delta_native_psnr'] for r in selected if r['scene'] == s]) for s in scenes])
            entry['psnr_win_fraction'] = float(np.mean([r['delta_native_psnr'] > 0 for r in selected]))
            entry['scene_mean_delta_psnr'] = float(deltas.mean())
            if len(scenes) >= 5:
                rng = np.random.default_rng(seed)
                estimates = rng.choice(deltas, (2000, len(deltas)), replace=True).mean(1)
                entry['ci95_low'], entry['ci95_high'] = map(float, np.quantile(estimates, [.025, .975]))
            else:
                entry['ci95_low'] = entry['ci95_high'] = None
            output.append(entry)
    return output


def run(args):
    if args.per_task < 1 or args.max_new_images < 0 or args.save_per_task < 0:
        raise ValueError('Invalid sample/processing limits')
    cfg = json.loads(args.study_config.read_text())
    ckpt = args.ckpt or Path(cfg['source_checkpoint'])
    checkpoint_hash = file_digest(ckpt)
    if args.ckpt is None and checkpoint_hash != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Configured source checkpoint changed')
    torch.set_num_threads(args.threads)
    torch.manual_seed(cfg['seed'])
    dataset = FullValidationDataset(dataset_args(cfg, 'validation'))
    if dataset.is_training:
        raise RuntimeError('Diagnostic must use the scene-held-out split')
    indices = select_indices(dataset, {1:args.per_task, 3:args.per_task, 4:0, 5:0, 6:0},
                             f'fre-attenuation-v1:{cfg["seed"]}')
    # Interleave tasks so the first two images provide a representative timing probe.
    by_task = {task:[i for i in indices if dataset.sample_ids[i]['de_type'] == task] for task in (1, 3)}
    indices = [group[j] for j in range(max(map(len, by_task.values())))
               for group in by_task.values() if j < len(group)]
    if any(len(group) != args.per_task for group in by_task.values()):
        raise ValueError(f'Not enough validation images: { {k:len(v) for k,v in by_task.items()} }')
    samples = []
    for index in indices:
        sample = dataset.sample_ids[index]
        # Hash the actual input and target bytes, not just directory metadata.
        original = Path(sample['clean_id']).resolve()
        target = Path(dataset._get_gt_name(str(original))).resolve() if sample['de_type'] == 3 else original
        samples.append(dict(index=index, task=TASK_NAMES[sample['de_type']], scene=validation_group_key(sample),
                            input=str(original), input_sha256=file_digest(original),
                            target=str(target), target_sha256=file_digest(target)))
    recipe = dict(version=1, checkpoint=str(ckpt.resolve()), checkpoint_sha256=checkpoint_hash,
                  source_epoch=int(cfg['source_epoch']), seed=cfg['seed'], samples=samples,
                  configurations=CONFIGS, precision='FP32-highest-no-TF32',
                  split='scene-held-out training validation, not independent test',
                  inference='whole image, center crop to multiple16; no tile/resize/AMP',
                  noise='same whole-image deterministic_noise seed0 as Star full validation',
                  masks='GT gradient q25/q75; rain near-clean <=2/255 in full3x3; affected >4/255',
                  descriptor='RGB mean luminance, vector finite differences; masked gradient L1',
                  save_per_task=args.save_per_task,
                  code_sha256=protocol_digest(dict(audit=file_digest(__file__),
                      parent=cfg['source_sha256'], dataset=file_digest(ROOT/'utils/dataset_utils.py'),
                      evaluation=file_digest(ROOT/'evaluate_experiment.py'))))
    if args.dry_run:
        print(json.dumps(recipe, indent=2)); return
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'audit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output/'manifest.json'
        if manifest.exists():
            if json.loads(manifest.read_text()) != json.loads(json.dumps(recipe)):
                raise RuntimeError('Audit protocol changed; use a new output directory')
        else:
            unexpected = [p for p in args.output.iterdir() if p.name != 'audit.lock']
            if unexpected:
                raise RuntimeError('Existing output has no matching manifest')
            atomic_json(manifest, recipe)
        progress_path = args.output/'progress.json'
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else dict(images=[], records=[])
        rows = progress['records']; done = {r['index'] for r in progress['images']}
        if len(done) == len(samples):
            print(f'Audit already complete: {args.output}'); return
        device = torch.device(args.device)
        if device.type == 'cuda':
            from experiments.official_msfn.run import ensure_gpu_idle
            ensure_gpu_idle()
        net = AdaIR(configuration='star_encoder_transfer_l2_joint').to(device).eval().requires_grad_(False)
        payload = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
        net.load_state_dict(clean_state_dict(payload), strict=True)
        versions = {k:v._version for k,v in net.state_dict(keep_vars=True).items()}
        previous_tf32 = torch.backends.cudnn.allow_tf32
        previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        started = time.monotonic(); processed = 0; timed_seconds = []
        try:
            with fp32_evaluation(net):
                for position, sample in enumerate(samples):
                    if sample['index'] in done:
                        continue
                    t0 = time.monotonic()
                    metadata, x, y = dataset[sample['index']]
                    x, y = x[None].to(device), y[None].to(device)
                    task = int(metadata[1]); masks = masks_for(x, y, task)
                    fixed = dict(psnr=tensor_metrics(x,y)[0], ssim=tensor_metrics(x,y)[1],
                                 **diagnostics(x,x,y,masks))
                    roi = fixed_roi(masks.get('near_clean_structure', masks['texture']))
                    ordinal = by_task[task].index(sample['index'])
                    visual = args.output/'images'/sample['task']/f'{ordinal:02d}-{Path(sample["input"]).stem}'
                    if ordinal < args.save_per_task:
                        save_rgb(visual/'input.png', x); save_rgb(visual/'target.png', y)
                        save_rgb(visual/'input-roi.png', x, roi); save_rgb(visual/'target-roi.png', y, roi)
                        atomic_json(visual/'roi.json', dict(xyxy=roi, selection='GT/input mask only',
                            input=sample['input'], task=sample['task']))
                    native = None; baseline = None; group_rows = []
                    for name, scale, alpha in CONFIGS:
                        if scale is None:
                            output = net(x).float(); native = output
                        else:
                            with attenuate(net, scale, alpha):
                                output = net(x).float()
                        if not torch.isfinite(output).all():
                            raise RuntimeError(f'Nonfinite output: {sample["input"]}, {name}')
                        psnr, ssim = tensor_metrics(output, y)
                        metrics = dict(psnr=psnr, ssim=ssim, **diagnostics(output,x,y,masks))
                        if scale is None:
                            baseline = metrics
                        row = dict(index=sample['index'], task=sample['task'], image=sample['input'],
                                   scene=sample['scene'], configuration=name, height=y.shape[-2], width=y.shape[-1],
                                   **metrics, output_change_rms=float((output-native).square().mean().sqrt()))
                        for reference, record in (('native',baseline), ('input',fixed)):
                            for key, value in metrics.items():
                                if key.endswith(('_pixels','_fraction')):
                                    continue
                                row[f'delta_{reference}_{key}'] = value-record[key] if value is not None and record[key] is not None else None
                        group_rows.append(row)
                        if ordinal < args.save_per_task:
                            save_rgb(visual/f'{name}.png', output)
                            save_rgb(visual/f'{name}-roi.png', output, roi)
                    # Alpha1 must reproduce original output exactly on the first image.
                    if not progress['images']:
                        for scale in ('fre1','fre2','fre3'):
                            with attenuate(net,scale,1.):
                                check = net(x).float()
                            if not torch.equal(check,native):
                                raise RuntimeError(f'Alpha1 identity check failed: {scale}')
                    rows.extend(group_rows)
                    elapsed = time.monotonic()-t0; timed_seconds.append(elapsed)
                    progress['images'].append(dict(**sample, height=y.shape[-2], width=y.shape[-1],
                        input_metrics=fixed, roi_xyxy=roi, seconds=elapsed))
                    progress['records'] = rows
                    atomic_json(progress_path,progress)
                    write_csv(args.output/'per_image.csv',rows)
                    summary = summarize(rows,cfg['seed'])
                    atomic_json(args.output/'summary.json',summary); write_csv(args.output/'summary.csv',summary)
                    processed += 1
                    eta = np.mean(timed_seconds)*sum(s['index'] not in {r['index'] for r in progress['images']} for s in samples)
                    print(f'Fre audit {len(progress["images"])}/{len(samples)} {sample["task"]} '
                          f'{y.shape[-2]}x{y.shape[-1]}: 7 configs {elapsed:.1f}s; '
                          f'native PSNR {baseline["psnr"]:.4f}; estimated remaining {eta/60:.1f}min',flush=True)
                    if args.max_new_images and processed >= args.max_new_images:
                        break
            if versions != {k:v._version for k,v in net.state_dict(keep_vars=True).items()}:
                raise RuntimeError('Model state was modified during inference')
            if any(p.grad is not None for p in net.parameters()):
                raise RuntimeError('Unexpected parameter gradients')
            if file_digest(ckpt) != checkpoint_hash:
                raise RuntimeError('Checkpoint changed during audit')
            complete = len(progress['images']) == len(samples)
            atomic_json(args.output/('complete.json' if complete else 'probe.json'),dict(
                complete=complete, images=len(progress['images']), configurations=7, forwards=len(rows),
                seconds_this_invocation=time.monotonic()-started, no_training=True, checkpoint_unchanged=True,
                limitations=['Exploratory sensitivity only, not trained causal ablation.',
                    'Masks/projections are proxies, not semantic labels.',
                    'GT-aided ROI/masks are diagnostic only, not deployable inference inputs.',
                    'Near-clean preservation assessed on rain; denoising uses GT texture/flat errors.',
                    'Same selection validation previously used in research; not independent test.']))
        finally:
            torch.backends.cudnn.allow_tf32 = previous_tf32
            torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-config',type=Path,default=ROOT/'experiment_results/frequency_loss/frequency-loss-all-v1/fft/configuration.json')
    p.add_argument('--ckpt',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'experiment_results/fre_attenuation_audit/star25-rain20-noise25-20-v1')
    p.add_argument('--per-task',type=int,default=20)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--save-per-task',type=int,default=2)
    p.add_argument('--max-new-images',type=int,default=0,help='Timing probe; resume same directory without this flag')
    p.add_argument('--dry-run',action='store_true')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
