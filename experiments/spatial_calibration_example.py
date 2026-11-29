"""Illustrative Rain100L image24 diagnostic; NOT training/test-set selection.

Reuse the frozen spatial calibration probe without changing its recipe. GT
supplies a proxy gate only, no clean values. All image24 ROIs predate this test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_experiment import clean_state_dict, load_rgb, to_tensor
from experiments.spatial_calibration_audit import MODES, protection_map, spatial_intervention
from experiments.relation_source_audit import DEFAULT_SOURCE
from experiments.stage_structure_audit import metrics
from experiments.frequency_interaction_audit import save_image, write_csv
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]
ROI = (190, 25, 310, 170)


def regional_metrics(prediction, target, degraded, roi=ROI):
    """Use identical FULL-image GT/input masks for whole-image and ROI scores."""
    clipped = prediction.clamp(0, 1)
    gy, gx = torch.gradient(target.mean(1), dim=(-2, -1))
    energy = (gy.square()+gx.square()).sqrt()
    edge = energy > torch.quantile(energy.flatten(1), .75, dim=1)[:, None, None]
    residual = (degraded-target).abs().amax(1, keepdim=True)
    near = F.avg_pool2d((residual <= 2/255.).float(), 3, 1, 1)[:, 0] >= 1.
    masks = dict(near_clean_structure=edge & near, rain_affected=residual[:, 0] > 4/255.)
    error = (clipped-target).square().mean(1)
    ey, ex = torch.gradient(clipped-target, dim=(-2, -1))
    gradient_error = (ey.square()+ex.square()).mean(1)
    x0, y0, x1, y1 = roi
    roi_mask = torch.zeros_like(edge); roi_mask[:, y0:y1, x0:x1] = True
    if not (0 <= x0 < x1 <= target.shape[-1] and 0 <= y0 < y1 <= target.shape[-2]):
        raise ValueError('Historical ROI outside image; do not silently change it')
    result = {}
    for prefix, area in (('whole', torch.ones_like(edge)), ('roi', roi_mask)):
        result[prefix+'_mse'] = float(error[area].mean())
        for name, mask in masks.items():
            selected = area & mask
            result[prefix+'_'+name+'_pixels'] = int(selected.sum())
            result[prefix+'_'+name+'_mse'] = float(error[selected].mean()) if selected.any() else None
            result[prefix+'_'+name+'_gradient_mse'] = float(gradient_error[selected].mean()) if selected.any() else None
    return result


def comparison(output, images, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    order = ('input', 'target', 'official', 'native', 'fixed', 'protected')
    titles = ('Rainy input', 'Clean target', 'Official AdaIR', 'AFEM source', 'Fixed mix 25%', 'GT-proxy spatial mix')
    x0, y0, x1, y1 = ROI
    lookup = {r['mode']: r for r in rows}
    fig, axes = plt.subplots(2, 6, figsize=(21, 8))
    for j, (key, title) in enumerate(zip(order, titles)):
        value = images[key].detach().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        axes[0, j].imshow(value)
        axes[0, j].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='red', linewidth=1))
        axes[1, j].imshow(value[y0:y1, x0:x1], interpolation='nearest')
        score = lookup[key]['psnr'] if key in lookup else None
        axes[0, j].set_title(title+(f'\nPSNR {score:.4f}' if score is not None else ''))
        for ax in axes[:, j]: ax.axis('off')
    fig.suptitle('Rain100L image 24; same full-image FP32 inference and historical grid ROI\nGT-proxy map is diagnostic only, NOT a trained blind method')
    fig.tight_layout(); fig.savefig(output/'24-comparison.png', dpi=180); plt.close(fig)
    # Identical color scale for each output error; separate difference panel.
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    errors = {}
    for key in ('native', 'fixed', 'protected'):
        errors[key] = (images[key].clamp(0, 1)-images['target']).abs().mean(1)[0, y0:y1, x0:x1].cpu().numpy()
    maximum = float(np.quantile(np.concatenate([e.ravel() for e in errors.values()]), .99))
    for ax, (key, value) in zip(axes[:3], errors.items()):
        ax.imshow(value, vmin=0, vmax=maximum, cmap='magma'); ax.set_title(key+' |output-GT|'); ax.axis('off')
    gain = errors['native']-errors['protected']; bound = max(float(np.abs(gain).max()), 1e-8)
    im = axes[3].imshow(gain, cmap='RdBu', vmin=-bound, vmax=bound)
    axes[3].set_title('Native error - protected error\nBlue: improved; red: worsened'); axes[3].axis('off')
    fig.colorbar(im, ax=axes[3], shrink=.7)
    fig.suptitle('Fixed grid ROI: equal-scale absolute error maps, differences not enhanced RGB details')
    fig.tight_layout(); fig.savefig(output/'24-roi-errors.png', dpi=180); plt.close(fig)


@torch.inference_mode()
def run(args):
    from experiments.adair_skip_matching.runtime import inspect_source, load_payload, source_digest
    from experiments.bottleneck_afem.model import AdaIR
    from net.model_original import AdaIR as OfficialAdaIR
    if args.output.exists(): raise FileExistsError('Choose a fresh output; previous results are preserved')
    from experiments.official_msfn.run import ensure_gpu_idle
    if args.device == 'cuda': ensure_gpu_idle()
    cfg, epoch, digest = inspect_source(DEFAULT_SOURCE)
    prior_dir = ROOT/'experiment_results/spatial_calibration_audit/afem26-v1'
    prior = json.loads((prior_dir/'settings.json').read_text())
    if digest != prior['checkpoint_sha256'] or file_digest(ROOT/'experiments/spatial_calibration_audit.py') != prior['audit_sha256']:
        raise RuntimeError('Source/probe changed; do not mix image24 with previous recipe')
    torch.set_num_threads(2); torch.manual_seed(prior['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    x, y = (to_tensor(load_rgb(p), torch.device(args.device)) for p in (args.image, args.target))
    net = AdaIR(configuration='bottleneck_afem_rfem_afem').eval().requires_grad_(False)
    net.load_state_dict(clean_state_dict(load_payload(DEFAULT_SOURCE)), strict=True); net.to(args.device)
    protect = protection_map(x, y, 3, prior['protection_dilation'])
    images = dict(input=x, target=y); rows = []
    for mode in MODES:
        with spatial_intervention(net, protect, mode, prior['beta']) as stats:
            changed = net(x).float()
        if not torch.isfinite(changed).all(): raise RuntimeError('Nonfinite output')
        rows.append(dict(mode=mode, gt_assisted=mode not in ('native', 'fixed'),
                         **stats[0], **metrics(x, y, changed), **regional_metrics(changed, y, x)))
        images[mode] = changed
        print(mode+': '+json.dumps(rows[-1]), flush=True)
    del net
    official = OfficialAdaIR().eval().requires_grad_(False)
    official.load_state_dict(clean_state_dict(load_payload(ROOT/'ckpt/adair5d.ckpt')), strict=True)
    official.to(args.device); images['official'] = official(x).float()
    rows.append(dict(mode='official', gt_assisted=False, **metrics(x, y, images['official']),
                     **regional_metrics(images['official'], y, x)))
    rows.append(dict(mode='input', gt_assisted=False, **metrics(x, y, x), **regional_metrics(x, y, x)))
    base = next(r for r in rows if r['mode'] == 'native')
    for row in rows:
        row['delta_psnr_vs_afem_source'] = row['psnr']-base['psnr']
        for key in ('whole_near_clean_structure_mse', 'whole_rain_affected_mse',
                    'roi_near_clean_structure_mse', 'roi_near_clean_structure_gradient_mse',
                    'roi_rain_affected_mse', 'roi_mse'):
            row[key+'_change_pct_vs_afem_source'] = (100*(row[key]/base[key]-1) if row.get(key) is not None and base.get(key, 0) > 0 else None)
    args.output.mkdir(parents=True)
    for key, image in images.items():
        save_image(args.output/(key+'.png'), image)
        x0, y0, x1, y1 = ROI; save_image(args.output/(key+'-roi.png'), image[..., y0:y1, x0:x1])
    save_image(args.output/'gt-protection-proxy.png', protect.expand(-1, 3, -1, -1))
    comparison(args.output, images, rows)
    settings = dict(source=str(DEFAULT_SOURCE), source_sha256=digest, source_epoch=epoch,
        source_code_digest=source_digest(), diagnostic_sha256=file_digest(__file__),
        prior_probe_sha256=prior['audit_sha256'], prior_fingerprint=prior['fingerprint'],
        image=str(args.image), target=str(args.target), input_sha256=file_digest(args.image),
        target_sha256=file_digest(args.target), roi_xyxy=ROI,
        roi_origin='Historical rain_background_audit / rain24-star25-v1 ROI; not outcome-selected',
        inference='FP32 whole image, center crop multiple16, no resize/tiling/TF32',
        no_training=True, illustrative_test_image=True,
        limitations=['GT-assisted position map, not blind inference; no GT V/features.',
                     'Single previously discussed test image; not for tuning, training, or checkpoint selection.',
                     'Proxy structure/rain masks fixed across outputs; not semantic segmentation.',
                     'Lower structure error is not proof that all missing grid information was restored.'])
    settings['fingerprint'] = protocol_digest(settings)
    atomic_json(args.output/'settings.json', settings)
    atomic_json(args.output/'metrics.json', dict(rows=rows))
    write_csv(args.output/'metrics.csv', rows)
    print('Saved: '+str(args.output), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', type=Path, default=Path('/home/ecust/project/data/test/derain/Rain100L/input/24.png'))
    p.add_argument('--target', type=Path, default=Path('/home/ecust/project/data/test/derain/Rain100L/target/24.png'))
    p.add_argument('--output', type=Path, default=ROOT/'experiment_results/spatial_calibration_audit/rain24-v1')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    run(p.parse_args())
