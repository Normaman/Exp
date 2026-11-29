"""Frozen Rain100L case diagnostics: real channel attention, feature responses,
uncalibrated final-head readouts, and final-output intervention sensitivity.

No training, probes, GT inference inputs, or changes to model implementations.
Internal spatial RMS maps are NOT pixel attention or semantic rain masks.
"""
from contextlib import contextmanager
import argparse
import gc
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from evaluate_experiment import clean_state_dict, load_rgb, to_tensor
from experiments.fre_attenuation_audit import gray_gradient, masks_for, save_rgb, write_csv
from experiments.fre_attenuation_case import DEFAULT_ROIS, case_metrics
from experiments.frequency_loss.runtime import DEFAULT_SOURCE
from experiments.star_encoder.validation import fp32_evaluation
from net.model_original import Attention, Chanel_Cross_Attention
from utils.evaluation_progress import atomic_json, file_digest

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('patch_embed', 'encoder_level1', 'down1_2', 'encoder_level2',
          'down2_3', 'encoder_level3', 'down3_4', 'latent', 'fre1',
          'decoder_level3', 'fre2', 'decoder_level2', 'fre3',
          'decoder_level1', 'refinement')
LIMITATIONS = [
    'Spatial RMS maps show feature magnitude, NOT semantic rain confidence or pixel attention.',
    'MDTA/TKSA/cross-attention matrices index channels within heads, NOT image coordinates.',
    'Layerwise RMS displays use their own percentile scales; brightness across layers is not information retention.',
    'Same final RGB head applied early is uncalibrated. Early readout quality is not a calibrated stage output.',
    'Attenuation tests change feature distributions: final-output sensitivity is not unique or irreversible deletion.',
    'GT is used only for output metrics and fixed structure descriptors, never for model inference.',
    'One known test failure is exploratory, not a benchmark, training signal, or checkpoint-selection criterion.',
    'Official and Star checkpoints have different training histories; this is not a causal training ablation.',
]


def rms_map(value):
    return value.detach().float().square().mean(1)[0].sqrt().cpu().numpy()


def channel_attention(module, inputs):
    """Reconstruct the actual effective channel matrix; validate output elsewhere."""
    x = inputs[0]
    if isinstance(module, Chanel_Cross_Attention):
        q = module.q_dwconv(module.q(x))
        k, v = module.kv_dwconv(module.kv(inputs[1])).chunk(2, 1)
        heads = module.num_head
    else:
        q, k, v = module.qkv_dwconv(module.qkv(x)).chunk(3, 1)
        heads = module.num_heads
    b, c, h, w = q.shape
    q, k, v = [t.reshape(b, heads, c // heads, h*w) for t in (q, k, v)]
    logits = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)) * module.temperature
    if hasattr(module, 'component_weights'):
        parts = module.component_weights(logits)
        weights = module.mixture_logits.float().softmax(0)
        matrix = (parts * weights[:, None, None, None, None]).sum(0)
    else:
        matrix = logits.softmax(-1)
    aggregated = (matrix @ v).reshape(b, c, h, w)
    return matrix, aggregated, module.project_out(aggregated)


@contextmanager
def capture(net, image):
    """Hooks return None, hence do not replace forward values."""
    data = dict(maps={}, matrices={}, channels={}, shapes={}, readouts={}, attention_checks={})
    handles = []

    def feature(name):
        def hook(module, inputs, output):
            if not isinstance(output, torch.Tensor) or output.ndim != 4:
                return
            data['maps'][name] = rms_map(output)
            data['shapes'][name] = list(output.shape)
            if name in STAGES:
                data['channels'][name] = output[0, :8].detach().float().cpu().numpy()
                before = inputs[1] if name.startswith('fre') else inputs[0]
                if before.shape == output.shape:
                    data['maps'][name+'__update'] = rms_map(output-before)
            if name.startswith(('decoder_level1.', 'refinement.')) and name.count('.') == 1:
                data['readouts'][name] = (net.output(output)+image).detach().float().cpu()
        return hook

    def attention(name):
        def hook(module, inputs, output):
            matrix, aggregated, reconstructed = channel_attention(module, inputs)
            error = float((output-reconstructed).abs().max())
            if not torch.allclose(output, reconstructed, atol=2e-6, rtol=2e-5):
                raise RuntimeError(f'Attention reconstruction mismatch {name}: {error}')
            data['attention_checks'][name] = error
            data['matrices'][name] = matrix[0].detach().float().cpu().numpy()
            data['maps'][name+'__aggregated_V'] = rms_map(aggregated)
        return hook

    names = dict(net.named_modules())
    # Star's _stage iterates blocks directly, so Sequential.forward hooks never
    # fire there. First/last-block boundaries work for BOTH implementations.
    stage_inputs = {}
    for name in STAGES:
        stage = names[name]
        if isinstance(stage, torch.nn.Sequential):
            def before(module, inputs, name=name):
                stage_inputs[name] = inputs[0]
            def after(module, inputs, output, name=name):
                feature(name)(module, (stage_inputs.pop(name),), output)
            handles.append(stage[0].register_forward_pre_hook(before))
            handles.append(stage[-1].register_forward_hook(after))
    for name, module in names.items():
        block = name.count('.') == 1 and name.split('.')[0] in STAGES and name.split('.')[1].isdigit()
        branch = name.endswith(('.attn', '.ffn', '.channel_cross_l', '.channel_cross_h',
                              '.channel_cross_agg', '.frequency_refine'))
        gate = name.endswith(('.SpatialGate', '.ChannelGate', '.attn.spatial'))
        if (name in STAGES and not isinstance(module, torch.nn.Sequential)) or block or branch or gate:
            handles.append(module.register_forward_hook(feature(name)))
        if isinstance(module, (Attention, Chanel_Cross_Attention)):
            handles.append(module.register_forward_hook(attention(name)))
    try:
        yield data
    finally:
        for handle in reversed(handles):
            handle.remove()


def conditions():
    rows = []
    for stage in ('encoder_level1', 'encoder_level2', 'encoder_level3', 'latent',
                  'decoder_level3', 'decoder_level2', 'decoder_level1', 'refinement'):
        rows.append(dict(name=stage+'.all_attn_x0.9', targets='group:'+stage, gain=.9))
    for scale in ('fre1', 'fre2', 'fre3'):
        rows.append(dict(name=scale+'.aggregation_x0.9', targets=scale+'.channel_cross_agg', gain=.9))
    # Prespecified follow-ups from the historical case24 audit, not selected here.
    for name in ('decoder_level1.1.attn', 'decoder_level2.3.attn', 'decoder_level1.2.attn'):
        rows.append(dict(name=name+'_x0.75', targets=name, gain=.75))
    # Inspect the final refinement block separately; early readouts alone are
    # not evidence that it actually damages the final restoration.
    for part in ('attn', 'ffn'):
        name = 'refinement.3.'+part
        rows.append(dict(name=name+'_x0.75', targets=name, gain=.75))
    return rows


@contextmanager
def attenuate(net, condition):
    target = condition['targets']
    modules = ([b.attn for b in net.get_submodule(target[6:])] if target.startswith('group:')
               else [net.get_submodule(target)])
    handles = []
    try:
        for module in modules:
            handles.append(module.register_forward_hook(
                lambda module, inputs, output: output * condition['gain']))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()


def crop_map(value, roi, image_hw):
    h, w = image_hw
    x0, y0, x1, y1 = roi
    value = F.interpolate(torch.as_tensor(value)[None, None].float(), (h, w),
                          mode='bilinear', align_corners=False)[0, 0].numpy()
    return value[y0:y1, x0:x1]


def plot_maps(directory, data, roi, image_hw):
    import matplotlib.pyplot as plt
    for suffix, names in (
        ('stages', [n for n in STAGES if n in data['maps']]),
        ('attention_branch', [n for n in data['maps'] if n.endswith('.attn')]),
        ('fre_paths', [n for n in data['maps'] if n.startswith(('fre1.', 'fre2.', 'fre3.'))]),
    ):
        columns = 5
        fig, axes = plt.subplots(math.ceil(len(names)/columns), columns,
                                 figsize=(16, 3.1*math.ceil(len(names)/columns)), squeeze=False)
        for ax, name in zip(axes.flat, names):
            value = crop_map(data['maps'][name], roi, image_hw)
            hi = max(float(np.quantile(value, .99)), 1e-12)
            ax.imshow(value, cmap='magma', vmin=0, vmax=hi, interpolation='nearest')
            ax.set_title(name.replace('encoder_', 'enc_').replace('decoder_', 'dec_')+
                         f'\nlocal p99={hi:.3g}', fontsize=8)
        for ax in axes.flat:
            ax.axis('off')
        fig.suptitle('Fixed grid ROI | feature RMS, NOT pixel attention | per-panel scales', fontsize=12)
        fig.tight_layout(); fig.savefig(directory/f'feature_{suffix}_roi.png', dpi=140); plt.close(fig)
    # Full-image stage responses preserve context; grids are upsampled for display only.
    fig, axes = plt.subplots(3, 5, figsize=(16, 10), squeeze=False)
    for ax, name in zip(axes.flat, STAGES):
        value = data['maps'][name]
        ax.imshow(value, cmap='magma', vmin=0, vmax=max(float(np.quantile(value, .99)), 1e-12))
        ax.set_title(f'{name}\n{data["shapes"][name]}', fontsize=8)
    for ax in axes.flat: ax.axis('off')
    fig.suptitle('Native-resolution feature RMS | independent scales | not a clean-image readout')
    fig.tight_layout(); fig.savefig(directory/'feature_stages_full.png', dpi=140); plt.close(fig)
    names = list(data['matrices'])
    fig, axes = plt.subplots(math.ceil(len(names)/6), 6, figsize=(18, 2.6*math.ceil(len(names)/6)), squeeze=False)
    for ax, name in zip(axes.flat, names):
        value = data['matrices'][name].mean(0)
        ax.imshow(value, cmap='viridis', vmin=0, vmax=max(float(value.max()), 1e-12))
        ax.set_title(name.replace('encoder_', 'enc_').replace('decoder_', 'dec_'), fontsize=7)
        ax.set_xlabel('key channel', fontsize=7); ax.set_ylabel('query channel', fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in list(axes.flat)[len(names):]: ax.axis('off')
    fig.suptitle('Real effective channel-attention matrices (head mean); NOT image coordinates')
    fig.tight_layout(); fig.savefig(directory/'channel_attention_matrices.png', dpi=140); plt.close(fig)


def plot_rgb(directory, outputs, roi, title):
    import matplotlib.pyplot as plt
    names = list(outputs)
    fig, axes = plt.subplots(math.ceil(len(names)/4), 4,
                             figsize=(13, 3.5*math.ceil(len(names)/4)), squeeze=False)
    x0, y0, x1, y1 = roi
    for ax, name in zip(axes.flat, names):
        value = outputs[name][0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        ax.imshow(value[y0:y1, x0:x1], interpolation='nearest'); ax.set_title(name, fontsize=9)
    for ax in axes.flat: ax.axis('off')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(); fig.savefig(directory, dpi=160); plt.close(fig)


def output_error_figure(path, image, target, prediction, masks, roi):
    import matplotlib.pyplot as plt
    x0, y0, x1, y1 = roi
    gradient_error = (gray_gradient(prediction.clamp(0, 1))-gray_gradient(target)).abs().mean(1)[0].cpu().numpy()
    removed = (image-prediction.clamp(0, 1)).abs().mean(1)[0].cpu().numpy()
    fields = [('Absolute removed signal (not rain mask)', removed),
              ('GT gradient error', gradient_error),
              ('Near-clean GT structure mask', masks['near_clean_structure'][0].cpu().numpy())]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, field) in zip(axes, fields):
        value = field[y0:y1, x0:x1]
        hi = max(float(np.quantile(value.astype(float), .99)), 1e-12)
        ax.imshow(value, cmap='magma', vmin=0, vmax=hi); ax.set_title(name, fontsize=9); ax.axis('off')
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def run(args):
    import matplotlib
    matplotlib.use('Agg')
    if args.output.exists():
        raise FileExistsError(f'Preserve previous results; choose a fresh --output: {args.output}')
    if args.device == 'cuda':
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    torch.set_num_threads(2); torch.manual_seed(20261013)
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    xp, yp = args.data_root/'input'/f'{args.image}.png', args.data_root/'target'/f'{args.image}.png'
    image, target = to_tensor(load_rgb(xp), device), to_tensor(load_rgb(yp), device)
    if image.shape != target.shape: raise ValueError('Unaligned input and target')
    roi = tuple(args.roi or DEFAULT_ROIS[args.image]); x0, y0, x1, y1 = roi
    h, w = image.shape[-2:]
    if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h: raise ValueError('ROI out of bounds')
    masks = masks_for(image, target, 3)
    args.output.mkdir(parents=True)
    atomic_json(args.output/'manifest.json', dict(image=str(xp), target=str(yp),
        input_sha256=file_digest(xp), target_sha256=file_digest(yp), roi_xyxy=roi,
        roi_coordinates='Coordinates in benchmark center-crop-to-multiple16 arrays, not original file pixels',
        inference='whole image FP32-highest/noTF32; no tiling, resize, autocast, or GT input',
        arms=args.arms, no_training=True, limitations=LIMITATIONS, code_sha256=file_digest(__file__),
        interventions=conditions() if not args.no_interventions else []))
    save_rgb(args.output/'input.png', image); save_rgb(args.output/'target.png', target)
    summary, comparison = [], {'Input': image.cpu(), 'Clean GT': target.cpu()}
    started = time.monotonic()
    for arm in args.arms:
        if arm == 'official':
            from net.model_original import AdaIR
            net, ckpt = AdaIR(), ROOT/'ckpt/adair5d.ckpt'
        else:
            from experiments.star_encoder_transfer.model import AdaIR
            net, ckpt = AdaIR(configuration='star_encoder_transfer_l2_joint'), args.star_ckpt
        digest = file_digest(ckpt)
        payload = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
        net.load_state_dict(clean_state_dict(payload), strict=True); del payload
        net = net.to(device).eval().requires_grad_(False)
        versions = {k: v._version for k, v in net.state_dict(keep_vars=True).items()}
        directory = args.output/arm; directory.mkdir()
        with fp32_evaluation(net):
            with capture(net, image) as data: prediction = net(image).float()
            reference = net(image).float()
            if not torch.equal(prediction, reference): raise RuntimeError('Hooks altered native output')
            if not torch.isfinite(prediction).all(): raise RuntimeError('Nonfinite output')
            native = case_metrics(prediction, image, target, masks, roi)
            rows = [dict(condition='native', **native, output_change_rms=0.,
                         delta_psnr=0., delta_roi_psnr=0., delta_protected_gradient_l1=0.)]
            outputs = {'Input': image.cpu(), 'Clean GT': target.cpu(), 'Native': prediction.cpu()}
            np.savez_compressed(directory/'feature_rms_maps.npz', **data['maps'])
            np.savez_compressed(directory/'first8_feature_channels.npz', **data['channels'])
            np.savez_compressed(directory/'channel_attention_per_head.npz', **data['matrices'])
            save_rgb(directory/'native.png', prediction); save_rgb(directory/'native_roi.png', prediction, roi)
            atomic_json(directory/'capture.json', dict(shapes=data['shapes'],
                attention_reconstruction_max_abs=data['attention_checks'], hooks_bitwise_identity=True,
                star_blocks='StarAttention is multiplicative modulation, has no Q/K attention matrix',
                checkpoint=str(ckpt), checkpoint_sha256=digest, native_metrics=native))
            print(f'{arm}: native whole/ROI PSNR {native["psnr"]:.4f}/{native["roi_psnr"]:.4f}; '
                  f'{len(data["matrices"])} verified attention matrices', flush=True)
            readout_rows = []
            for name, value in data['readouts'].items():
                readout_rows.append(dict(stage=name, calibrated=False,
                    **case_metrics(value.to(device), image, target, masks, roi)))
                save_rgb(directory/'uncalibrated_readouts'/f'{name}.png', value)
            write_csv(directory/'uncalibrated_readouts.csv', readout_rows)
            plot_rgb(directory/'uncalibrated_readouts_roi.png', data['readouts'], roi,
                     'Same FINAL RGB head applied early: UNCALIBRATED; not proof of deletion stage')
            plot_maps(directory, data, roi, (h, w))
            output_error_figure(directory/'removed_signal_and_structure_error.png', image, target, prediction, masks, roi)
            if not args.no_interventions:
                for condition in conditions():
                    with attenuate(net, condition): changed = net(image).float()
                    if not torch.isfinite(changed).all(): raise RuntimeError('Nonfinite intervention')
                    metrics = case_metrics(changed, image, target, masks, roi)
                    rows.append(dict(condition=condition['name'], **metrics,
                        output_change_rms=float((changed-prediction).square().mean().sqrt()),
                        delta_psnr=metrics['psnr']-native['psnr'],
                        delta_roi_psnr=metrics['roi_psnr']-native['roi_psnr'],
                        delta_protected_gradient_l1=metrics['roi_protected_gradient_l1']-native['roi_protected_gradient_l1']
                        if metrics['roi_protected_gradient_l1'] is not None and native['roi_protected_gradient_l1'] is not None else None))
                    save_rgb(directory/'interventions'/f'{condition["name"]}.png', changed, roi)
                    if condition['gain'] == .75: outputs[condition['name']] = changed.cpu()
            write_csv(directory/'sensitivity.csv', rows)
            plot_rgb(directory/'native_and_interventions_roi.png', outputs, roi,
                     'Fixed grid ROI | frozen weights | interventions are sensitivity, not trained models')
        if versions != {k: v._version for k, v in net.state_dict(keep_vars=True).items()}:
            raise RuntimeError('Model state mutated')
        if any(p.grad is not None for p in net.parameters()): raise RuntimeError('Unexpected gradients')
        if file_digest(ckpt) != digest: raise RuntimeError('Checkpoint changed')
        comparison[arm] = prediction.cpu()
        summary.append(dict(arm=arm, **native))
        print(f'{arm}: finished {len(rows)} configurations; elapsed {time.monotonic()-started:.1f}s', flush=True)
        del net, data, reference, prediction
        gc.collect()
        if device.type == 'cuda': torch.cuda.empty_cache()
    write_csv(args.output/'native_metrics.csv', summary)
    plot_rgb(args.output/'official_vs_star_roi.png', comparison, roi,
             'Rain100L fixed background ROI: input, GT, official AdaIR, selected Star encoder')
    atomic_json(args.output/'complete.json', dict(complete=True, no_training=True,
        seconds=time.monotonic()-started, checkpoints_unchanged=True))
    print(f'Saved: {args.output}', flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', choices=('24', '74'), default='24')
    p.add_argument('--roi', nargs=4, type=int)
    p.add_argument('--data-root', type=Path, default=Path('/home/ecust/project/data/test/derain/Rain100L'))
    p.add_argument('--star-ckpt', type=Path, default=DEFAULT_SOURCE)
    p.add_argument('--arms', nargs='+', choices=('official', 'star'), default=['official', 'star'])
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--no-interventions', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
