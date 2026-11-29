"""Display actual removed signal versus paired GT corruption on a fixed ROI.

All residuals retain their signs and float precision. GT is diagnostic only;
it is NEVER passed to a restoration model. No training or checkpoint mutation.
"""
import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_experiment import clean_state_dict, load_rgb, to_tensor
from experiments.fre_attenuation_audit import gray_gradient, masks_for, save_rgb, write_csv
from experiments.fre_attenuation_case import DEFAULT_ROIS, case_metrics
from experiments.frequency_loss.runtime import DEFAULT_SOURCE
from experiments.grid_stage_localization import direction_descriptor
from experiments.rain24_feature_maps import attenuate
from experiments.star_encoder.validation import fp32_evaluation
from utils.evaluation_progress import atomic_json, file_digest

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = (
    ('native', None),
    ('decoder1_MDTA2_x0.75', 'decoder_level1.1.attn'),
    ('decoder2_MDTA4_x0.75', 'decoder_level2.3.attn'),
    ('last_GDFN_x0.75', 'refinement.3.ffn'),
)
LIMITATIONS = [
    'Known test case, exploratory only: not population-level evidence or a tuning criterion.',
    'R_actual=X-output; R_true=X-GT; excess=R_actual-R_true=GT-output exactly.',
    'Excess removal is a signed re-expression of restoration error, NOT an independent metric or semantic rain mask.',
    'Positive excess-gradient alignment with GT is directional attenuation evidence, not a literal percentage of lost information.',
    'GT-derived masks and axes are evaluation-only. No GT inference input or model fitting.',
    'All residual arrays/descriptor metrics use raw FP32 output; benchmark PSNR/SSIM use final clamping.',
    'Single-branch attenuation is a distribution-shifting intervention, NOT a deployable method or trained ablation.',
    'A strong response in a hidden feature is not itself evidence of semantic rain classification.',
]


def residuals(image, target, prediction):
    actual, true = image-prediction, image-target
    return actual, true, actual-true


def direction_gains(value, descriptor):
    mask, axes, reference, _ = descriptor
    gradients = gray_gradient(value)[0, :, mask[0]].double()
    response = axes.T @ gradients
    return (response*reference).sum(1)/reference.square().sum(1)


def describe(image, target, prediction, masks, roi, descriptor):
    actual, true, excess = residuals(image, target, prediction)
    mask = descriptor[0]
    gain = direction_gains(prediction, descriptor)
    actual_gain = direction_gains(actual, descriptor)
    true_gain = direction_gains(true, descriptor)
    excess_gain = direction_gains(excess, descriptor)
    x0, y0, x1, y1 = roi
    def mae_255(value):
        return float(value.abs().mean(1)[mask].mean()*255)
    record = dict(**case_metrics(prediction, image, target, masks, roi),
        protected_actual_removal_mae_255=mae_255(actual),
        protected_true_removal_mae_255=mae_255(true),
        protected_excess_removal_mae_255=mae_255(excess),
        raw_output_outside_01_fraction=float(((prediction<0)|(prediction>1)).float().mean()),
        raw_roi_excess_mae_255=float(excess[..., y0:y1, x0:x1].abs().mean()*255),
        identity_max_abs=float((excess-(target-prediction)).abs().max()))
    for i in range(2):
        record.update({f'direction{i}_output_gain_raw': float(gain[i]),
                       f'direction{i}_actual_removed_gain': float(actual_gain[i]),
                       f'direction{i}_true_removed_gain': float(true_gain[i]),
                       f'direction{i}_excess_removed_gain': float(excess_gain[i])})
    return record


def crop(value, roi, rgb=False):
    x0, y0, x1, y1 = roi
    value = value.detach().float().cpu()[0, :, y0:y1, x0:x1]
    return value.permute(1, 2, 0).numpy() if rgb else value.mean(0).numpy()


def shared_limit(values, roi):
    data = np.concatenate([np.abs(crop(v, roi)).ravel() for v in values])
    return max(float(np.quantile(data, .995)), 1/255.)


def plot_arm(path, image, target, outputs, roi, removed_limit, excess_limit):
    import matplotlib.pyplot as plt
    labels = ['GT reference']+list(outputs)
    values = [target]+list(outputs.values())
    fig, axes = plt.subplots(3, len(labels), figsize=(3.2*len(labels), 9), squeeze=False)
    for j, (name, value) in enumerate(zip(labels, values)):
        actual, true, excess = residuals(image, target, value)
        axes[0, j].imshow(np.clip(crop(value, roi, True), 0, 1), interpolation='nearest')
        axes[0, j].set_title(name, fontsize=10)
        im1 = axes[1, j].imshow(crop(actual, roi), cmap='RdBu_r', vmin=-removed_limit,
                               vmax=removed_limit, interpolation='nearest')
        im2 = axes[2, j].imshow(crop(excess, roi), cmap='RdBu_r', vmin=-excess_limit,
                               vmax=excess_limit, interpolation='nearest')
    axes[0, 0].set_ylabel('Restored RGB', fontsize=10)
    axes[1, 0].set_ylabel('Removed signal: X - output', fontsize=10)
    axes[2, 0].set_ylabel('Excess: GT - output', fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=.065, right=.92, top=.89, bottom=.04, hspace=.1, wspace=.08)
    fig.colorbar(im1, cax=fig.add_axes([.935, .35, .012, .24]), label='Signed gray / [0,1] units')
    fig.colorbar(im2, cax=fig.add_axes([.935, .06, .012, .24]), label='Signed gray / [0,1] units')
    fig.suptitle('Fixed background ROI | paired GT rain vs actual removed signal\n'
                 'Red = positive, blue = negative; residual signs retained; shared scales across models', fontsize=12)
    fig.savefig(path, dpi=160); plt.close(fig)


def plot_key(path, image, target, prediction, masks, roi, removed_limit, excess_limit):
    import matplotlib.pyplot as plt
    actual, true, excess = residuals(image, target, prediction)
    fig, axes = plt.subplots(1, 5, figsize=(15, 4))
    axes[0].imshow(np.clip(crop(target, roi, True), 0, 1), interpolation='nearest')
    axes[0].set_title('Clean GT grid')
    axes[1].imshow(crop(true, roi), cmap='RdBu_r', vmin=-removed_limit, vmax=removed_limit)
    axes[1].set_title('True rain: X - GT')
    axes[2].imshow(crop(actual, roi), cmap='RdBu_r', vmin=-removed_limit, vmax=removed_limit)
    axes[2].set_title('Actually removed: X - output')
    axes[3].imshow(crop(excess, roi), cmap='RdBu_r', vmin=-excess_limit, vmax=excess_limit)
    axes[3].set_title('Excess: GT - output')
    x0, y0, x1, y1 = roi
    axes[4].imshow(masks['near_clean_structure'][0, y0:y1, x0:x1].cpu().numpy(),
                   cmap='gray', vmin=0, vmax=1)
    axes[4].set_title('GT structure / near-clean input')
    for ax in axes: ax.axis('off')
    fig.suptitle('Star encoder native | signed residuals, not feature heatmaps or semantic rain masks', fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def run(args):
    import matplotlib
    matplotlib.use('Agg')
    if args.output.exists(): raise FileExistsError(f'Choose a fresh --output: {args.output}')
    if args.device == 'cuda':
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    torch.set_num_threads(2); torch.manual_seed(20261013)
    torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(args.device)
    xp, yp = args.data_root/'input'/f'{args.image}.png', args.data_root/'target'/f'{args.image}.png'
    image, target = to_tensor(load_rgb(xp), device), to_tensor(load_rgb(yp), device)
    if image.shape != target.shape: raise ValueError('Input and GT not aligned')
    roi=tuple(DEFAULT_ROIS[args.image]); masks=masks_for(image, target, 3)
    descriptor=direction_descriptor(target, masks, roi)
    axes=descriptor[1].cpu().numpy()
    input_gains=direction_gains(image, descriptor).cpu().tolist()
    args.output.mkdir(parents=True)
    manifest=dict(image=str(xp), target=str(yp), roi_xyxy=roi, input_sha256=file_digest(xp),
        target_sha256=file_digest(yp), code_sha256=file_digest(__file__),
        inference='FP32/noTF32/whole image; benchmark center-crop16; no resizing/tiling/GT inference input',
        masks='GT gradient top quartile AND input/GT max RGB difference <=2/255 at all 3x3 neighbors',
        direction_axes_dy_dx=axes.tolist(),
        stripe_tangent_degrees_from_right_in_image_xy=[float((np.degrees(np.arctan2(axes[0,i],axes[1,i]))+90)%180) for i in range(2)],
        gt_direction_energies=descriptor[3].tolist(), protected_pixels=int(descriptor[0].sum()),
        input_direction_gains=input_gains, no_training=True, conditions=CONDITIONS, limitations=LIMITATIONS)
    atomic_json(args.output/'manifest.json', manifest)
    save_rgb(args.output/'input_roi.png', image, roi); save_rgb(args.output/'gt_roi.png', target, roi)
    outputs={}; rows=[]; hashes={}; started=time.monotonic()
    for arm in ('official', 'star'):
        if arm=='official':
            from net.model_original import AdaIR
            net, checkpoint=AdaIR(),ROOT/'ckpt/adair5d.ckpt'
        else:
            from experiments.star_encoder_transfer.model import AdaIR
            net, checkpoint=AdaIR(configuration='star_encoder_transfer_l2_joint'),args.star_ckpt
        digest=file_digest(checkpoint); hashes[arm]=dict(path=str(checkpoint),sha256=digest)
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
        net.load_state_dict(clean_state_dict(payload),strict=True);del payload
        net=net.to(device).eval().requires_grad_(False)
        versions={k:v._version for k,v in net.state_dict(keep_vars=True).items()}
        outputs[arm]={}
        with fp32_evaluation(net):
            for name, module in CONDITIONS:
                if module is None: prediction=net(image).float()
                else:
                    with attenuate(net, dict(targets=module, gain=.75)):
                        prediction=net(image).float()
                if not torch.isfinite(prediction).all(): raise RuntimeError('Nonfinite output')
                metrics=describe(image, target, prediction, masks, roi, descriptor)
                rows.append(dict(arm=arm,condition=name,**metrics))
                outputs[arm][name]=prediction.cpu()
                save_rgb(args.output/arm/f'{name}_roi.png',prediction,roi)
                print(f'{arm}/{name}: ROI {metrics["roi_psnr"]:.4f}; direction gains '
                      f'{metrics["direction0_output_gain_raw"]:.4f}, {metrics["direction1_output_gain_raw"]:.4f}',flush=True)
        if versions!={k:v._version for k,v in net.state_dict(keep_vars=True).items()}:raise RuntimeError('State mutated')
        if any(p.grad is not None for p in net.parameters()):raise RuntimeError('Unexpected gradients')
        if file_digest(checkpoint)!=digest:raise RuntimeError('Checkpoint changed')
        del net;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    image,target=image.cpu(),target.cpu()
    all_signals=[residuals(image,target,p) for group in outputs.values() for p in group.values()]
    removed_limit=shared_limit([s for signals in all_signals for s in signals[:2]],roi)
    excess_limit=shared_limit([signals[2] for signals in all_signals],roi)
    arrays=dict(input=image.numpy(),target=target.numpy(),true_removed=(image-target).numpy(),
                protected_mask=descriptor[0].cpu().numpy())
    for arm, predictions in outputs.items():
        plot_arm(args.output/arm/'removed_signal_comparison.png',image,target,predictions,roi,removed_limit,excess_limit)
        for name,prediction in predictions.items():
            actual,true,excess=residuals(image,target,prediction)
            for kind,value in (('output_raw',prediction),('actual_removed',actual),('excess_removed',excess)):
                arrays[f'{arm}__{name}__{kind}']=value.numpy()
    plot_key(args.output/'grid24_removed_evidence.png',image,target,outputs['star']['native'],masks,roi,removed_limit,excess_limit)
    np.savez_compressed(args.output/'raw_float_signals.npz',**arrays)
    write_csv(args.output/'metrics.csv',rows)
    atomic_json(args.output/'report.json',dict(manifest=manifest,checkpoints=hashes,metrics=rows,
        display=dict(removed_symmetric_limit=removed_limit,excess_symmetric_limit=excess_limit,
                     grayscale='Arithmetic RGB mean; raw signed values; each row shares a scale across BOTH models'),
        complete=True,no_training=True,checkpoints_unchanged=True,seconds=time.monotonic()-started))
    print('Saved:',args.output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',choices=('24','74'),default='24')
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test/derain/Rain100L'))
    p.add_argument('--star-ckpt',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
