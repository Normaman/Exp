"""Single Rain100L illustrative case: original/soft/Star and seven Fre configs.

Test-case inspection only, never training, checkpoint selection or new tuning.
Fixed previously documented background ROI; all metrics use float outputs.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from evaluate_experiment import clean_state_dict, load_rgb, to_tensor
from experiments.fre_attenuation_audit import (CONFIGS, attenuate, diagnostics,
    gray_gradient, masks_for, save_rgb, write_csv)
from experiments.frequency_loss.runtime import DEFAULT_SOURCE
from experiments.soft_tksa.model import AdaIR as SoftAdaIR
from experiments.star_encoder_transfer.model import AdaIR as StarAdaIR
from experiments.star_encoder.validation import fp32_evaluation, tensor_metrics
from net.model_original import AdaIR as OriginalAdaIR
from utils.evaluation_progress import atomic_json, file_digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROIS = {'24':(190,25,310,170),'74':(5,193,225,242)}


def case_metrics(prediction, image, target, masks, roi):
    psnr,ssim = tensor_metrics(prediction,target)
    x0,y0,x1,y1 = roi
    crop = (...,slice(y0,y1),slice(x0,x1))
    rp,rs = tensor_metrics(prediction[crop],target[crop])
    roi_mask = torch.zeros_like(masks['texture'])
    roi_mask[:,y0:y1,x0:x1] = True
    protected = masks['near_clean_structure'] & roi_mask
    pred = prediction.float().clamp(0,1)
    grad,gtgrad = gray_gradient(pred),gray_gradient(target)
    # Descriptor metrics use full-image gradients before cropping, avoiding ROI edge effects.
    gradient_error = (grad-gtgrad).abs().mean(1)
    reference_energy = gtgrad.square().sum(1)
    def mean(field,mask):
        return float(field[mask].mean()) if mask.any() else None
    return dict(psnr=psnr,ssim=ssim,roi_psnr=rp,roi_ssim=rs,
        roi_gradient_l1=mean(gradient_error,roi_mask),
        roi_protected_pixels=int(protected.sum()),
        roi_protected_gradient_l1=mean(gradient_error,protected),
        roi_protected_rgb_mse=mean((pred-target).square().mean(1),protected),
        roi_gradient_energy_ratio=float(grad.square().sum(1)[roi_mask].sum()/reference_energy[roi_mask].sum().clamp_min(1e-12)),
        **diagnostics(prediction,image,target,masks))


def plot(outputs,target,masks,roi,directory,records,image_id):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    x0,y0,x1,y1 = roi
    def array(value):
        return value.detach().float().clamp(0,1)[0].permute(1,2,0).cpu().numpy()
    def crop(value):
        return array(value)[y0:y1,x0:x1]
    titles={'input':'Rainy input','target':'Clean GT','official':'Official AdaIR',
        'soft_tksa':'Soft + TKSA epoch40','native':'Soft + TKSA + L2 Star epoch25'}
    names=['input','target','official','soft_tksa','native']
    fig,axes = plt.subplots(2,5,figsize=(17,9),gridspec_kw={'height_ratios':[1.5,1]})
    for j,name in enumerate(names):
        axes[0,j].imshow(array(outputs[name]));axes[0,j].add_patch(Rectangle(
            (x0,y0),x1-x0,y1-y0,fill=False,edgecolor='red',linewidth=.8))
        axes[0,j].set_title(titles[name],fontsize=10)
        axes[1,j].imshow(crop(outputs[name]),interpolation='nearest')
        if name!='target':
            row=next(r for r in records if r['configuration']==name)
            axes[1,j].set_title(f'ROI PSNR {row["roi_psnr"]:.2f}; SSIM {row["roi_ssim"]:.3f}',fontsize=10)
        for ax in axes[:,j]:ax.axis('off')
    fig.suptitle(f'Rain100L {image_id}: fixed grid ROI; whole-image inference, no ROI-only inference',fontsize=13)
    fig.tight_layout();fig.savefig(directory/'baseline_structure_comparison.png',dpi=180);plt.close(fig)
    names=['target']+[name for name,_,_ in CONFIGS]
    fig,axes=plt.subplots(2,4,figsize=(12,9))
    for ax,name in zip(axes.flat,names):
        ax.imshow(crop(outputs[name]),interpolation='nearest');ax.axis('off')
        ax.set_title(titles.get(name,name),fontsize=10)
    fig.suptitle('Same fixed ROI: six whole-Fre sensitivity interventions, not trained variants',fontsize=12)
    fig.tight_layout();fig.savefig(directory/'fre_interventions_roi.png',dpi=180);plt.close(fig)
    # Display identical-scale absolute RGB errors; no per-panel auto normalization.
    names=['input','official','soft_tksa','native']
    errors=[(outputs[name].clamp(0,1)-target).abs().mean(1)[0,y0:y1,x0:x1].cpu().numpy() for name in names]
    vmax=max(float(np.quantile(value,.99)) for value in errors)
    fig,axes=plt.subplots(1,5,figsize=(15,4))
    for ax,name,error in zip(axes[:4],names,errors):
        handle=ax.imshow(error,cmap='magma',vmin=0,vmax=vmax);ax.set_title(titles[name],fontsize=10);ax.axis('off')
    axes[4].imshow(masks['near_clean_structure'][0,y0:y1,x0:x1].cpu().numpy(),cmap='gray',vmin=0,vmax=1)
    axes[4].set_title('Near-clean GT structure mask',fontsize=10);axes[4].axis('off')
    fig.colorbar(handle,ax=list(axes[:4]),fraction=.025,pad=.02)
    fig.suptitle('Absolute RGB error against GT, shared color scale; mask uses input/GT only')
    fig.savefig(directory/'roi_errors_and_mask.png',dpi=180,bbox_inches='tight');plt.close(fig)


def run(args):
    from experiments.official_msfn.run import ensure_gpu_idle
    if args.device=='cuda':ensure_gpu_idle()
    directory=args.output or ROOT/f'experiment_results/fre_attenuation_audit/rain{args.image}-star25-v1'
    if directory.exists():
        raise FileExistsError(f'Preserving existing case results: {directory}; use --output for a new directory')
    root=Path('/home/ecust/project/data/test/derain/Rain100L')
    input_path,target_path=root/f'input/{args.image}.png',root/f'target/{args.image}.png'
    roi=tuple(args.roi) if args.roi else DEFAULT_ROIS[args.image]
    torch.set_num_threads(2);torch.manual_seed(20261013)
    device=torch.device(args.device)
    image,target=to_tensor(load_rgb(input_path),device),to_tensor(load_rgb(target_path),device)
    x0,y0,x1,y1=roi
    if not (0<=x0<x1<=image.shape[-1] and 0<=y0<y1<=image.shape[-2]):
        raise ValueError('ROI lies outside the evaluated image')
    sources=dict(official=ROOT/'ckpt/adair5d.ckpt',
        soft_tksa=ROOT/'experiment_checkpoints/soft-tksa-extension-v1-b2-soft-40-seed20261013/best-balanced.ckpt',
        native=args.ckpt)
    hashes={name:file_digest(path) for name,path in sources.items()}
    directory.mkdir(parents=True)
    atomic_json(directory/'manifest.json',dict(image=str(input_path),target=str(target_path),
        input_sha256=file_digest(input_path),target_sha256=file_digest(target_path),roi_xyxy=roi,
        roi_origin='Previously documented figure24/74 background coordinates, not intervention-selected',
        checkpoint_paths={k:str(p) for k,p in sources.items()},checkpoint_hashes=hashes,
        inference='FP32 whole image, center crop multiple16, no resize, tile, autocast or TF32',
        scope='Illustrative standard-test image only; never training or checkpoint selection',
        code_sha256=file_digest(__file__),audit_code_sha256=file_digest(ROOT/'experiments/fre_attenuation_audit.py')))
    masks=masks_for(image,target,3);records=[];outputs={'input':image,'target':target};feature_scales={}
    records.append(dict(configuration='input',**case_metrics(image,image,target,masks,roi)))
    started=time.monotonic();cudnn_tf32=torch.backends.cudnn.allow_tf32
    matmul_tf32=torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    try:
        for name in ('official','soft_tksa','native'):
            net=(OriginalAdaIR() if name=='official' else SoftAdaIR(configuration='soft_tksa_soft')
                 if name=='soft_tksa' else StarAdaIR(configuration='star_encoder_transfer_l2_joint'))
            net=net.to(device).eval().requires_grad_(False)
            net.load_state_dict(clean_state_dict(torch.load(sources[name],map_location='cpu',weights_only=False,mmap=True)),strict=True)
            with fp32_evaluation(net):
                handles=[]
                if name=='native':
                    for scale in ('fre1','fre2','fre3'):
                        def capture(module,inputs,output,scale=scale):
                            feature_scales[scale]=dict(input_rms=float(inputs[1].square().mean().sqrt()),
                                output_rms=float(output.square().mean().sqrt()),para2_mean=float(module.para2.mean()))
                        handles.append(getattr(net,scale).register_forward_hook(capture))
                try:prediction=net(image).float()
                finally:
                    for handle in handles:handle.remove()
                if not torch.isfinite(prediction).all():raise RuntimeError('Nonfinite output')
                outputs[name]=prediction
                records.append(dict(configuration=name,**case_metrics(prediction,image,target,masks,roi)))
                print(f'{name}: whole/ROI PSNR {records[-1]["psnr"]:.4f}/{records[-1]["roi_psnr"]:.4f}',flush=True)
                if name=='native':
                    for label,scale,alpha in CONFIGS[1:]:
                        with attenuate(net,scale,alpha):prediction=net(image).float()
                        if not torch.isfinite(prediction).all():raise RuntimeError('Nonfinite intervention')
                        outputs[label]=prediction
                        records.append(dict(configuration=label,**case_metrics(prediction,image,target,masks,roi)))
                        print(f'{label}: whole/ROI PSNR {records[-1]["psnr"]:.4f}/{records[-1]["roi_psnr"]:.4f}',flush=True)
            del net
        for name,path in sources.items():
            if file_digest(path)!=hashes[name]:raise RuntimeError('Checkpoint changed')
        for name,value in outputs.items():
            save_rgb(directory/f'{name}.png',value)
            save_rgb(directory/f'{name}-roi.png',value,roi)
            np.save(directory/f'{name}-roi-float.npy',value.detach().float().cpu().numpy()[...,y0:y1,x0:x1])
        write_csv(directory/'metrics.csv',records)
        atomic_json(directory/'metrics.json',records)
        atomic_json(directory/'feature_scales.json',feature_scales)
        plot(outputs,target,masks,roi,directory,records,args.image)
        atomic_json(directory/'complete.json',dict(complete=True,forward_passes=9,no_training=True,
            checkpoint_unchanged=True,seconds=time.monotonic()-started,
            limitations=['One known difficult case, not population-level evidence.',
                'Whole-Fre attenuation confounds feature scaling with frequency aggregation.',
                'Metrics use float outputs; saved PNGs are visualizations only.']))
        print(f'Saved case diagnostic: {directory}',flush=True)
    finally:
        torch.backends.cudnn.allow_tf32=cudnn_tf32;torch.backends.cuda.matmul.allow_tf32=matmul_tf32


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',choices=('24','74'),default='24')
    p.add_argument('--roi',nargs=4,type=int)
    p.add_argument('--ckpt',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    run(p.parse_args())
