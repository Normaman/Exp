"""Frozen-weight, single-site grid-error sensitivity localization.

GT-assisted query/gate interventions are diagnostic oracles, not deployable
restorations. Internal tensors are never rendered as RGB or called lost image
information. Native Fre para1/para2 are untouched. Includes a matched control
case74, stage screening and bounded block-level follow-up. No training.
"""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from evaluate_experiment import clean_state_dict,load_rgb,to_tensor
from experiments.frequency_loss.runtime import DEFAULT_SOURCE
from experiments.frequency_interaction_audit import intervention as legacy_intervention,match_rms
from experiments.fre_attenuation_audit import gray_gradient,masks_for,save_rgb,write_csv
from experiments.fre_attenuation_case import case_metrics,DEFAULT_ROIS
from experiments.star_encoder.validation import fp32_evaluation
from experiments.star_encoder_transfer.model import AdaIR
from utils.evaluation_progress import atomic_json,file_digest

ROOT=Path(__file__).resolve().parents[1]
STAGES=('encoder_level1','encoder_level2','encoder_level3','latent',
        'decoder_level3','decoder_level2','decoder_level1','refinement')


def conditions():
    rows=[dict(name='native',kind='native')]
    for scale in ('fre1','fre2','fre3'):
        for band in ('high','low'):
            op=f'guide_{band}_clean_rms'
            rows.append(dict(name=f'{scale}.{op}',kind='guide',target=scale,operation=op))
        for gate in ('channel','spatial'):
            rows.append(dict(name=f'{scale}.{gate}_clean_rms',kind='gate',target=scale,gate=gate,mode='clean',mix=1.))
            for mix in (.5,1.):
                rows.append(dict(name=f'{scale}.{gate}_flat_mix{mix:g}_rms',kind='gate',
                    target=scale,gate=gate,mode='flat',mix=mix))
    for stage in STAGES:
        for part in ('attn','ffn'):
            rows.append(dict(name=f'{stage}.{part}_gain0.9',kind='group',target=stage,part=part,gain=.9))
    return rows


@contextmanager
def intervene(net,condition,clean):
    if net.training:raise ValueError('Diagnostic requires eval()')
    kind=condition['kind'];handles=[];stats=[]
    if kind=='guide':
        with legacy_intervention(net,clean,condition['target'],condition['operation']):yield stats
        return
    try:
        if kind=='gate':
            fre=getattr(net,condition['target'])
            channel=condition['gate']=='channel'
            gate=fre.frequency_refine.ChannelGate if channel else fre.frequency_refine.SpatialGate
            cache={}
            if condition['mode']=='clean':
                def prepare(module,inputs):
                    _,feature=inputs[:2]
                    high,low=fre.fft(F.interpolate(clean,feature.shape[-2:],mode='bilinear',align_corners=False))
                    value=fre.channel_cross_h(low,feature) if channel else fre.channel_cross_l(high,feature)
                    # Bypass our output hook while computing an oracle gate.
                    cache['gate']=gate.forward(value)
                handles.append(fre.register_forward_pre_hook(prepare))
            def replace_gate(module,inputs,output):
                if condition['mode']=='clean':
                    replacement=cache['gate']
                else:
                    dims=(1,) if channel else (-2,-1)
                    replacement=output.square().mean(dims,keepdim=True).sqrt().expand_as(output)
                mixed=output+condition['mix']*(replacement-output)
                changed=match_rms(mixed,output)
                old=output.float().square().mean().sqrt()
                stats.append(dict(native_rms=float(old),changed_rms=float(changed.float().square().mean().sqrt()),
                    change_relative_rms=float((changed-output).float().square().mean().sqrt()/old.clamp_min(1e-12))))
                return changed
            handles.append(gate.register_forward_hook(replace_gate))
        elif kind in ('group','part'):
            modules=([net.get_submodule(condition['target'])] if kind=='part' else
                     [getattr(block,condition['part']) for block in getattr(net,condition['target'])])
            for module in modules:
                handles.append(module.register_forward_hook(lambda module,inputs,output:output*condition['gain']))
        elif kind!='native':raise ValueError(kind)
        yield stats
    finally:
        for handle in reversed(handles):handle.remove()


def direction_descriptor(target,masks,roi):
    """Two axes from the GT structure tensor only; no predicted-image selection."""
    x0,y0,x1,y1=roi
    mask=torch.zeros_like(masks['texture'])
    mask[:,y0+1:y1-1,x0+1:x1-1]=True
    mask &= masks['near_clean_structure']
    gradients=gray_gradient(target)[0,:,mask[0]].double()
    eigenvalues,axes=torch.linalg.eigh((gradients@gradients.T).cpu())
    axes=axes.to(target.device)
    reference=axes.T@gradients
    if int(mask.sum())<20 or float(eigenvalues.min())<1e-8:
        raise ValueError('Insufficient GT structure for directional diagnostic')
    return mask,axes,reference,eigenvalues


def measure(prediction,image,target,masks,roi,descriptor):
    result=case_metrics(prediction,image,target,masks,roi)
    mask,axes,reference,_=descriptor
    gradients=gray_gradient(prediction.float().clamp(0,1))[0,:,mask[0]].double()
    projected=axes.T@gradients
    gains=(projected*reference).sum(1)/reference.square().sum(1)
    result.update(direction0_gain=float(gains[0]),direction1_gain=float(gains[1]))
    return result


def run(args):
    from experiments.official_msfn.run import ensure_gpu_idle
    if args.device=='cuda':ensure_gpu_idle()
    if args.output.exists():raise FileExistsError('Preserve existing audit; use a new output directory')
    torch.set_num_threads(2);torch.manual_seed(20261013)
    device=torch.device(args.device)
    net=AdaIR(configuration='star_encoder_transfer_l2_joint').to(device).eval().requires_grad_(False)
    checkpoint_hash=file_digest(args.ckpt)
    net.load_state_dict(clean_state_dict(torch.load(args.ckpt,map_location='cpu',weights_only=False,mmap=True)),strict=True)
    versions={k:v._version for k,v in net.state_dict(keep_vars=True).items()}
    args.output.mkdir(parents=True)
    inventory=[];cases={}
    for name in ('24','74'):
        directory=Path('/home/ecust/project/data/test/derain/Rain100L')
        xp,yp=directory/f'input/{name}.png',directory/f'target/{name}.png'
        x,y=to_tensor(load_rgb(xp),device),to_tensor(load_rgb(yp),device)
        masks=masks_for(x,y,3);roi=DEFAULT_ROIS[name]
        descriptor=direction_descriptor(y,masks,roi)
        cases[name]=dict(x=x,y=y,masks=masks,roi=roi,descriptor=descriptor)
        inventory.append(dict(image=name,input=str(xp),target=str(yp),input_sha256=file_digest(xp),
            target_sha256=file_digest(yp),roi_xyxy=roi,gt_axes_dy_dx=descriptor[1].cpu().tolist(),
            gt_eigenvalues=descriptor[3].tolist()))
    planned=conditions()
    atomic_json(args.output/'manifest.json',dict(checkpoint=str(args.ckpt),checkpoint_sha256=checkpoint_hash,
        code_sha256=file_digest(__file__),cases=inventory,conditions=planned,
        precision='FP32-highest,noTF32',inference='whole image, cropbase16, no resize/tile',
        method='Native Fre scales unchanged. Single-site RMS-matched gate/query interventions; additive branches scaled0.9.',
        bounded_followup='Top two stage/part groups by case24 protected-gradient improvement; each block gain0.9/0.75; same controls case74.',
        limitations=['Sensitivity, not a proof of a unique deletion layer or trained module benefit.',
            'GT-assisted queries/gates are oracles, NOT deployable restoration or benchmark scores.',
            'The two target-gradient axes are descriptor responses, not percent of retained image information.',
            'Two known test examples, exploratory only; not used for training/checkpoint selection.',
            'RMS matching controls scalar energy but not the full feature distribution.']))
    all_rows=[];detailed={};outputs={};started=time.monotonic()
    previous=(torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    def record(condition,phase):
        for name,case in cases.items():
            x,y=case['x'],case['y']
            with intervene(net,condition,y) as stats:prediction=net(x).float()
            if not torch.isfinite(prediction).all():raise RuntimeError('Nonfinite output')
            values=measure(prediction,x,y,case['masks'],case['roi'],case['descriptor'])
            if condition['kind']=='native':
                case['native_metrics']=values;case['native']=prediction
                outputs[name,'input']=x;outputs[name,'target']=y
                outputs[name,'native']=prediction
            row=dict(image=name,phase=phase,condition=condition['name'],kind=condition['kind'],
                     target=condition.get('target',''),**values,
                     output_change_rms=float((prediction-case['native']).square().mean().sqrt()))
            for key,value in values.items():
                if not key.endswith(('_pixels','_fraction')) and value is not None:
                    base=case['native_metrics'][key]
                    row['delta_'+key]=value-base if base is not None else None
            all_rows.append(row)
            detailed[name,condition['name']]=dict(condition=condition,perturbation=stats)
            # Full outputs are small, but retain only CPU copies for later fixed-ROI figures.
            outputs[name,condition['name']]=prediction.cpu()
        atomic_json(args.output/'progress.json',dict(records=all_rows,seconds=time.monotonic()-started))
        write_csv(args.output/'per_condition.csv',all_rows)
    try:
        with fp32_evaluation(net):
            for index,condition in enumerate(planned):
                record(condition,'coarse')
                if index%5==0 or index+1==len(planned):
                    print(f'Coarse {index+1}/{len(planned)} conditions, two cases; '
                          f'elapsed {time.monotonic()-started:.0f}s',flush=True)
            groups=[r for r in all_rows if r['image']=='24' and r['kind']=='group']
            groups.sort(key=lambda r:r['delta_roi_protected_gradient_l1'])
            selected=groups[:2]
            followup=[]
            for row in selected:
                original=next(c for c in planned if c['name']==row['condition'])
                for index in range(len(getattr(net,original['target']))):
                    target=f'{original["target"]}.{index}.{original["part"]}'
                    for gain in (.9,.75):
                        followup.append(dict(name=f'{target}_gain{gain:g}',kind='part',target=target,gain=gain))
            atomic_json(args.output/'followup.json',dict(selected_groups=[r['condition'] for r in selected],
                selection='post-hoc diagnostic selection on known case24, NOT deployable parameter selection',conditions=followup))
            for index,condition in enumerate(followup):
                record(condition,'fine')
                if index%5==0 or index+1==len(followup):
                    print(f'Fine {index+1}/{len(followup)} conditions, two cases; '
                          f'elapsed {time.monotonic()-started:.0f}s',flush=True)
        if versions!={k:v._version for k,v in net.state_dict(keep_vars=True).items()}:
            raise RuntimeError('Unexpected model state mutation')
        if any(p.grad is not None for p in net.parameters()):raise RuntimeError('Unexpected gradients')
        if file_digest(args.ckpt)!=checkpoint_hash:raise RuntimeError('Checkpoint changed')
        atomic_json(args.output/'perturbations.json',[dict(image=k[0],condition_name=k[1],**v) for k,v in detailed.items()])
        # Rank separately; do not interpret the top test-image diagnostic as a new method.
        ranked=sorted([r for r in all_rows if r['image']=='24' and r['kind']!='native'],
                      key=lambda r:r['delta_roi_protected_gradient_l1'])
        chosen=['native']+[r['condition'] for r in ranked[:5]]
        for name,case in cases.items():
            for label in ['input','target']+chosen:
                value=outputs[name,label]
                save_rgb(args.output/'images'/name/f'{label}.png',value)
                save_rgb(args.output/'images'/name/f'{label}-roi.png',value,case['roi'])
        atomic_json(args.output/'ranking.json',dict(case24_by_protected_gradient=ranked,
            case74=[r for r in all_rows if r['image']=='74'],selected_for_illustration=chosen))
        plot(args.output,chosen,cases,outputs,all_rows)
        atomic_json(args.output/'complete.json',dict(complete=True,seconds=time.monotonic()-started,
            conditions_per_case=len(planned)+len(followup),forward_images=len(all_rows),no_training=True,
            original_weights_unchanged=True))
        print('Baseline:',json.dumps(cases['24']['native_metrics']),flush=True)
        for row in ranked[:12]:
            print('TOP',row['condition'],'whole',row['psnr'],'roi',row['roi_psnr'],
                  'protected_gradient',row['roi_protected_gradient_l1'],
                  'direction0',row['direction0_gain'],'affected',row['rain_affected_mse'],flush=True)
        print('Saved:',args.output,flush=True)
    finally:
        torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32=previous


def plot(directory,chosen,cases,outputs,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['input','target']+chosen
    fig,axes=plt.subplots(2,len(labels),figsize=(3*len(labels),7),squeeze=False)
    for i,name in enumerate(cases):
        x0,y0,x1,y1=cases[name]['roi']
        for j,label in enumerate(labels):
            value=outputs[name,label].float().clamp(0,1)[0].permute(1,2,0).cpu().numpy()[y0:y1,x0:x1]
            axes[i,j].imshow(value,interpolation='nearest');axes[i,j].axis('off')
            axes[i,j].set_title(label.replace('.','\n',1),fontsize=9)
    fig.suptitle('Fixed ROI24 and ROI74: diagnostic interventions, not trained/deployable models')
    fig.tight_layout();fig.savefig(directory/'fixed_roi_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--output',type=Path,default=ROOT/'experiment_results/grid_stage_localization/star25-grid24-control74-v1')
    run(p.parse_args())
