"""Illustrative image24/74 audit AFTER training; no tuning/checkpoint selection.

Model inputs are degraded RGB only. GT is used solely for diagnostic metrics
and display, never for generating transfer weights or image corrections.
"""
import argparse
import json
from pathlib import Path
import torch
from evaluate_experiment import clean_state_dict, load_rgb, to_tensor
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.spatial_calibration_example import regional_metrics
from experiments.stage_structure_audit import metrics
from experiments.frequency_interaction_audit import save_image, write_csv
from experiments.star_encoder.validation import fp32_evaluation
from utils.evaluation_progress import atomic_json, file_digest
from .model import AdaIR, PREFIX
from .runtime import check, native_checkpoint, load_payload


def plot(path, images, roi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    keys = ('input', 'target', 'source', 'native', 'bypass', 'no_anchor', 'no_regeneration')
    labels = ('Rainy input', 'Clean target', 'Frozen AFEM26 source', 'Trained detail model',
              'Current backbone only', 'No transfer term', 'No regeneration term')
    fig, axes = plt.subplots(2, len(keys), figsize=(24, 8))
    x0, y0, x1, y1 = roi
    for j, (key, label) in enumerate(zip(keys, labels)):
        value = images[key].detach().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        axes[0, j].imshow(value); axes[0, j].set_title(label)
        axes[0, j].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='red', linewidth=1))
        axes[1, j].imshow(value[y0:y1, x0:x1], interpolation='nearest')
        for ax in axes[:, j]: ax.axis('off')
    fig.suptitle('Fixed historical ROI; SAME trained checkpoint for all inference interventions\nGT for evaluation only. Not an independent training ablation or proof of semantic confidence.')
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


@torch.inference_mode()
def run(args):
    if args.output.exists(): raise FileExistsError('Choose a new output; previous results preserved')
    if args.device == 'cuda':
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    payload = load_payload(args.ckpt)
    cfg = payload['hyper_parameters']['study_configuration']; check(cfg, training=False)
    _, epoch = native_checkpoint(args.ckpt, cfg)
    if file_digest(cfg['source_checkpoint']) != cfg['source_checkpoint_sha256']:
        raise RuntimeError('Frozen AFEM26 reference changed')
    torch.set_num_threads(2); torch.manual_seed(cfg['seed'])
    net = AdaIR(configuration=PREFIX+cfg['arm'], width=cfg['width']).eval().requires_grad_(False)
    net.load_state_dict(clean_state_dict(payload)); net.to(args.device); del payload
    source = Source(configuration='bottleneck_afem_rfem_afem').eval().requires_grad_(False)
    source.load_state_dict(clean_state_dict(load_payload(cfg['source_checkpoint']))); source.to(args.device)
    args.output.mkdir(parents=True)
    rows = []
    rois = {'24': (190, 25, 310, 170), '74': (5, 193, 225, 242)}
    input_records = []
    for name in args.images:
        paths = [args.data_root/'derain/Rain100L'/folder/(name+'.png') for folder in ('input', 'target')]
        x, y = (to_tensor(load_rgb(p), torch.device(args.device)) for p in paths)
        input_records.append(dict(image=name, input_sha256=file_digest(paths[0]), target_sha256=file_digest(paths[1])))
        images = dict(input=x, target=y)
        with fp32_evaluation(net, source):
            images['source'] = source(x).float()
            try:
                for mode in ('native', 'bypass', 'no_anchor', 'no_regeneration', 'mean_transfer', 'shuffle_transfer'):
                    net.set_detail_audit(mode); images[mode] = net(x).float()
            finally: net.set_detail_audit('native')
        for mode, prediction in images.items():
            if mode == 'target': continue
            if not torch.isfinite(prediction).all(): raise RuntimeError('Nonfinite image output')
            rows.append(dict(image=name, mode=mode, **metrics(x, y, prediction),
                **regional_metrics(prediction, y, x, rois[name])))
        directory = args.output/name; directory.mkdir()
        for mode, prediction in images.items():
            save_image(directory/(mode+'.png'), prediction)
            x0, y0, x1, y1 = rois[name]
            save_image(directory/(mode+'-roi.png'), prediction[..., y0:y1, x0:x1])
        plot(directory/'comparison.png', images, rois[name])
    atomic_json(args.output/'metrics.json', dict(records=rows))
    write_csv(args.output/'metrics.csv', rows)
    atomic_json(args.output/'manifest.json', dict(checkpoint=str(args.ckpt.resolve()), epoch=epoch,
        checkpoint_sha256=file_digest(args.ckpt), source_sha256=cfg['source_checkpoint_sha256'], inputs=input_records,
        roi_xyxy=rois, no_training=True, GT_for_metrics_only=True,
        note='Illustrative test cases, not training/selection samples; bypass uses CURRENT backbone, not frozen AFEM26.'))
    print('Saved illustrative audit: '+str(args.output))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path('/home/ecust/project/data/test'))
    p.add_argument('--images', nargs='+', choices=('24', '74'), default=['24', '74'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    run(p.parse_args())
