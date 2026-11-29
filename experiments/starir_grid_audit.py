"""Matched case24 restoration and bounded official-StarIR path interventions.

Compare official AdaIR, the two-block Star-encoder adaptation, and COMPLETE
official StarIR. No fitting, training, parameter editing, or GT inference input.
Frequency-neutral interventions replace learned FFT responses by identity while
retaining convolutions, normalizations, nonlinearities and residual connections.
"""
import argparse
from contextlib import contextmanager
import gc
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_experiment import clean_state_dict, load_rgb, to_tensor
from experiments.fre_attenuation_audit import masks_for, save_rgb, write_csv
from experiments.fre_attenuation_case import DEFAULT_ROIS
from experiments.frequency_loss.runtime import DEFAULT_SOURCE
from experiments.grid_stage_localization import direction_descriptor
from experiments.rain24_removed_signal import describe, direction_gains, residuals, shared_limit, plot_arm
from experiments.star_encoder.validation import fp32_evaluation
from utils.evaluation_progress import atomic_json, file_digest

ROOT=Path(__file__).resolve().parents[1]
ENCODERS=('encoder_level1','encoder_level2','encoder_level3')
DECODERS=('decoder_level3','decoder_level2','decoder_level1','refinement')
STAGES=ENCODERS+DECODERS


@contextmanager
def intervene(net, stages, mode, gain=.9):
    """Hook-only counterfactuals; every hook is removed even after an error."""
    if net.training: raise ValueError('Frozen eval only')
    handles=[]
    try:
        for stage in stages:
            for block in net.get_submodule(stage):
                if mode in ('attn_gain','ffn_gain'):
                    branch=block.attn if mode=='attn_gain' else block.ffn
                    handles.append(branch.register_forward_hook(lambda module,inputs,output:output*gain))
                elif mode=='attn_fft_identity':
                    cache={}
                    def capture_q(module,inputs,output,cache=cache):
                        cache['q']=output.chunk(2,1)[0]
                    def use_q(module,inputs,cache=cache):
                        return (cache.pop('q'),)
                    handles.append(block.attn.to_hidden_dw.register_forward_hook(capture_q))
                    handles.append(block.attn.norm.register_forward_pre_hook(use_q))
                elif mode=='ffn_fft_identity':
                    cache={}
                    def capture_base(module,inputs,output,cache=cache):cache['base']=output
                    def use_base(module,inputs,output,cache=cache):return cache.pop('base')
                    handles.append(block.ffn.project_out.register_forward_hook(capture_base))
                    handles.append(block.ffn.register_forward_hook(use_base))
                elif mode=='spatial_identity':
                    # SpatialOperation normally returns v*sigmoid(DWConv(v)).
                    handles.append(block.attn.spatial.register_forward_hook(lambda module,inputs,output:inputs[0]))
                elif mode=='channel_identity':
                    handles.append(block.attn.plain_channel.register_forward_hook(
                        lambda module,inputs,output:torch.ones_like(output)))
                else:raise ValueError(mode)
        yield
    finally:
        for handle in reversed(handles):handle.remove()


def conditions():
    rows=[]
    for stage in STAGES:
        for mode in ('attn_fft_identity','ffn_fft_identity','attn_gain','ffn_gain'):
            rows.append(dict(name=f'{stage}__{mode}',stages=[stage],mode=mode,gain=.9))
    for group,stages in (('encoder',ENCODERS),('decoder',DECODERS)):
        for mode in ('attn_fft_identity','ffn_fft_identity','attn_gain','ffn_gain'):
            rows.append(dict(name=f'{group}_all__{mode}',stages=list(stages),mode=mode,gain=.9))
    for mode in ('spatial_identity','channel_identity'):
        rows.append(dict(name=f'decoder_all__{mode}',stages=list(DECODERS),mode=mode,gain=.9))
    return rows


@contextmanager
def capture(net):
    maps={};handles=[]
    for name in ('patch_embed',*STAGES):
        def hook(module,inputs,output,name=name):
            maps[name]=output.float().square().mean(1)[0].sqrt().cpu().numpy()
        handles.append(net.get_submodule(name).register_forward_hook(hook))
    try:yield maps
    finally:
        for handle in reversed(handles):handle.remove()


def plot_features(path,maps,roi,shape):
    import matplotlib.pyplot as plt
    from experiments.rain24_feature_maps import crop_map
    fig,axes=plt.subplots(2,4,figsize=(13,7))
    for ax,(name,value) in zip(axes.flat,maps.items()):
        value=crop_map(value,roi,shape)
        ax.imshow(value,cmap='magma',vmin=0,vmax=max(float(np.quantile(value,.99)),1e-12))
        ax.set_title(name,fontsize=10)
    for ax in axes.flat:ax.axis('off')
    fig.suptitle('Official StarIR | stage RMS, independently scaled | not information-retention or rain masks')
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def run(args):
    import matplotlib
    matplotlib.use('Agg')
    if args.output.exists():raise FileExistsError(f'Choose a fresh --output: {args.output}')
    if args.device=='cuda':
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    torch.set_num_threads(2);torch.manual_seed(20261013)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(args.device);roi=DEFAULT_ROIS[args.image]
    xp,yp=[args.data_root/d/f'{args.image}.png' for d in ('input','target')]
    image,target=[to_tensor(load_rgb(p),device) for p in (xp,yp)]
    if image.shape!=target.shape:raise ValueError('Unaligned data')
    masks=masks_for(image,target,3);descriptor=direction_descriptor(target,masks,roi)
    args.output.mkdir(parents=True)
    manifest=dict(input=str(xp),target=str(yp),input_sha256=file_digest(xp),target_sha256=file_digest(yp),
        roi_xyxy=roi,input_shape=list(image.shape),no_training=True,
        input_protocol='same center-crop16, FP32-highest/noTF32, whole-image, no resize/tile/GT inference input',
        starir_padding='existing verified wrapper: right/bottom replicate to multiple32, then unpad',
        starir_padded_hw=[(v+31)//32*32 for v in image.shape[-2:]],
        shared_direction_mask_pixels=int(descriptor[0].sum()),direction_axes_dy_dx=descriptor[1].cpu().tolist(),
        input_direction_gains=[float(v) for v in direction_gains(image,descriptor)],
        conditions=[] if args.native_only else conditions(),
        code_sha256=file_digest(__file__),official_source_sha256=file_digest(ROOT/'third_party/starir_reference/official_all_in_one_model.py'),
        limitations=['One known failure image; not a benchmark or architecture/checkpoint-selection criterion.',
            'Different pretrained models/training histories: native comparison cannot isolate an architectural cause.',
            'Neutralizing a learned filter is an out-of-distribution sensitivity test, NOT retraining without FFT.',
            'Magnitude of interventions differs across modes; do not rank intrinsic module importance by raw deltas.',
            'Gradient gains are descriptor responses, NOT percentages of retained information.',
            'Only FFN/StarModule filter response is neutralized; all convolutions and residual paths remain.',
            'Spatial RMS features are not semantic rain masks; excess removal is exactly GT-output.'])
    atomic_json(args.output/'manifest.json',manifest)
    native_rows=[];screen_rows=[];outputs={};hashes={};screen_outputs={};started=time.monotonic()
    from net.model_original import AdaIR
    from experiments.star_encoder_transfer.model import AdaIR as EncoderAdaIR
    from experiments.starir_local_frequency.model import StarIR
    jobs=(('official_adair',lambda:AdaIR(),ROOT/'ckpt/adair5d.ckpt'),
          ('adair_star_encoder',lambda:EncoderAdaIR(configuration='star_encoder_transfer_l2_joint'),args.encoder_ckpt),
          ('official_starir',lambda:StarIR('baseline'),args.starir_ckpt))
    for name,factory,checkpoint in jobs:
        digest=file_digest(checkpoint);hashes[name]=dict(path=str(checkpoint),sha256=digest)
        net=factory()
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
        net.load_state_dict(clean_state_dict(payload),strict=True);del payload
        net=net.to(device).eval().requires_grad_(False)
        versions={k:v._version for k,v in net.state_dict(keep_vars=True).items()}
        with fp32_evaluation(net):
            if name=='official_starir':
                with capture(net) as maps:prediction=net(image).float()
                repeated=net(image).float()
                if not torch.equal(prediction,repeated):raise RuntimeError('Non-identical repeated native output')
                np.savez_compressed(args.output/'official_starir_feature_rms.npz',**maps)
                plot_features(args.output/'official_starir_stage_features.png',maps,roi,image.shape[-2:])
            else:prediction=net(image).float()
            if not torch.isfinite(prediction).all():raise RuntimeError('Nonfinite output')
            native=describe(image,target,prediction,masks,roi,descriptor)
            native_rows.append(dict(model=name,**native));outputs[name]=prediction.cpu()
            save_rgb(args.output/name/'native.png',prediction);save_rgb(args.output/name/'native_roi.png',prediction,roi)
            print(f'{name}: PSNR {native["psnr"]:.4f}, ROI {native["roi_psnr"]:.4f}, '
                  f'directions {native["direction0_output_gain_raw"]:.4f}/{native["direction1_output_gain_raw"]:.4f}',flush=True)
            if name=='official_starir' and not args.native_only:
                screen_rows.append(dict(condition='native',**native,delta_psnr=0.,delta_roi_psnr=0.,delta_direction0_gain=0.))
                selected={'encoder_all__attn_fft_identity','encoder_all__ffn_fft_identity',
                          'decoder_all__attn_fft_identity','decoder_all__ffn_fft_identity',
                          'decoder_all__spatial_identity','decoder_all__channel_identity'}
                for i,condition in enumerate(conditions()):
                    with intervene(net,condition['stages'],condition['mode'],condition['gain']):changed=net(image).float()
                    if not torch.isfinite(changed).all():raise RuntimeError('Nonfinite intervention')
                    metrics=describe(image,target,changed,masks,roi,descriptor)
                    screen_rows.append(dict(condition=condition['name'],**metrics,
                        delta_psnr=metrics['psnr']-native['psnr'],delta_roi_psnr=metrics['roi_psnr']-native['roi_psnr'],
                        delta_direction0_gain=metrics['direction0_output_gain_raw']-native['direction0_output_gain_raw']))
                    save_rgb(args.output/'official_starir'/'interventions'/f'{condition["name"]}_roi.png',changed,roi)
                    if condition['name'] in selected:screen_outputs[condition['name']]=changed.cpu()
                    write_csv(args.output/'starir_sensitivity.csv',screen_rows)
                    if (i+1)%7==0:print(f'StarIR path screening {i+1}/{len(conditions())}',flush=True)
        if versions!={k:v._version for k,v in net.state_dict(keep_vars=True).items()}:raise RuntimeError('State changed')
        if any(p.grad is not None for p in net.parameters()):raise RuntimeError('Unexpected gradients')
        if digest!=file_digest(checkpoint):raise RuntimeError('Checkpoint changed')
        del net;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    image,target=image.cpu(),target.cpu()
    all_outputs=[*outputs.values(),*screen_outputs.values()]
    signals=[residuals(image,target,p) for p in all_outputs]
    removed_limit=shared_limit([v for s in signals for v in s[:2]],roi)
    excess_limit=shared_limit([s[2] for s in signals],roi)
    # Cross-model figure uses only native outputs to avoid distorted scales from destructive interventions.
    native_signals=[residuals(image,target,p) for p in outputs.values()]
    native_removed=shared_limit([v for s in native_signals for v in s[:2]],roi)
    native_excess=shared_limit([s[2] for s in native_signals],roi)
    plot_arm(args.output/'native_removed_signal_comparison.png',image,target,outputs,roi,native_removed,native_excess)
    if screen_outputs:
        display={'native':outputs['official_starir'],**screen_outputs}
        plot_arm(args.output/'starir_filter_interventions.png',image,target,display,roi,removed_limit,excess_limit)
    arrays=dict(input=image.numpy(),target=target.numpy(),protected_mask=descriptor[0].cpu().numpy())
    for name,prediction in {**outputs,**screen_outputs}.items():arrays[name]=prediction.numpy()
    np.savez_compressed(args.output/'raw_float_outputs.npz',**arrays)
    write_csv(args.output/'native_metrics.csv',native_rows)
    atomic_json(args.output/'report.json',dict(complete=True,no_training=True,checkpoints_unchanged=True,
        checkpoints=hashes,manifest=manifest,native_metrics=native_rows,starir_sensitivity=screen_rows,
        native_shared_scales=dict(removed=native_removed,excess=native_excess),seconds=time.monotonic()-started))
    print('Saved:',args.output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',choices=('24','74'),default='24')
    p.add_argument('--data-root',type=Path,default=Path('/home/ecust/project/data/test/derain/Rain100L'))
    p.add_argument('--encoder-ckpt',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--starir-ckpt',type=Path,default=ROOT/'ckpt/StarIR-AIO-5D.ckpt')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--native-only',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
