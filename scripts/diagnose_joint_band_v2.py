"""Bounded CPU-only checkpoint diagnosis. No optimizer updates or model writes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from torch.nn import functional as F

from experiments.joint_band_recovery_v2.model import AdaIR,optimizer_groups
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets
from train_experiment import load_model_weights
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json,file_digest


def attention_probe(core,q,k,v,cq,ck):
    """Unshifted windows only; sample <=8 windows, no alteration of output."""
    b,_,h,w,_ = q.shape
    n,p = core.window,core.window**2
    ph,pw = ((h+n-1)//n)*n,((w+n-1)//n)*n
    def tokens(tensor):
        width = tensor.shape[-1]
        value = F.pad(tensor.permute(0,1,4,2,3),(0,pw-w,0,ph-h)).permute(0,1,3,4,2)
        value = core._partition(value)
        return value.reshape(value.shape[0],4*p,core.heads,width//core.heads).transpose(1,2).float()
    qt,kt,vt = map(tokens,(q,k,v))
    selected = torch.linspace(0,qt.shape[0]-1,min(8,qt.shape[0])).long()
    qt,kt,vt = qt[selected],kt[selected],vt[selected]
    logits = (F.normalize(qt,dim=-1)@F.normalize(kt,dim=-1).transpose(-2,-1))*core.log_temperature.float().clamp(-4,4).exp()
    logits += core.spatial_bias.float()[:,core.relative_index].repeat(1,4,4)[None]
    logits += core.band_bias.float().repeat_interleave(p,-2).repeat_interleave(p,-1)[None]
    allowed = core._allowed(h,w,ph,pw,0,q.device).repeat(b,1,1)[selected,None]
    bias = torch.zeros_like(logits)
    if cq is not None:
        a,z = tokens(cq)[selected],tokens(ck)[selected]
        bias = core.condition_strength.float().tanh()[None]*(F.normalize(a,dim=-1)@F.normalize(z,dim=-1).transpose(-2,-1))
    weights = allowed.expand_as(bias).float()
    row_mean = (bias*weights).sum(-1,keepdim=True)/weights.sum(-1,keepdim=True)
    centered = (bias-row_mean)*weights
    # Components constant over source-band positions are not local matching.
    within_band = bias.reshape(*bias.shape[:-1],4,p)
    within_band = within_band-within_band.mean(-1,keepdim=True)
    a = (logits+bias).masked_fill(~allowed,-torch.inf).softmax(-1)
    no_bias = logits.masked_fill(~allowed,-torch.inf).softmax(-1)
    uniform = weights/weights.sum(-1,keepdim=True)
    mass = a.reshape(a.shape[0],core.heads,4,p,4,p).sum(-1).mean((0,1,3))
    coeff_rms=[]
    for target in range(4):
        sources=[]
        for source in range(4):
            contribution=a[:,:,target*p:(target+1)*p,source*p:(source+1)*p]@vt[:,:,source*p:(source+1)*p]
            contribution=contribution.transpose(1,2).reshape(-1,p,core.value_width)
            contribution=F.linear(contribution,core.outputs[target].weight.float())
            sources.append(float(contribution.square().mean().sqrt()))
        coeff_rms.append(sources)
    return dict(condition_absmean=float(bias.abs().mean()),
        condition_key_centered_rms=float((centered.square().sum()/weights.sum()).sqrt()),
        condition_within_source_band_position_rms=float(within_band.square().mean().sqrt()),
        attention_row_l1_change_without_bias=float((a-no_bias).abs().sum(-1).mean()),
        attention_row_l1_distance_uniform=float((a-uniform).abs().sum(-1).mean()),
        source_band_value_rms=[float(v[:,i].square().mean().sqrt()) for i in range(4)],
        target_by_source_band_attention_mass=mass.tolist(),target_by_source_readout_contribution_rms=coeff_rms,
        windows=int(len(selected)),note="RMS contributions can cancel; do not interpret their ratios as additive energy fractions")


def derivatives(image):
    gray=image.float().mean(1,keepdim=True)
    kernel=torch.tensor([[[-1.,0,1],[-2,0,2],[-1,0,1]],[[-1.,-2,-1],[0,0,0],[1,2,1]]])[:,None]/8
    return F.conv2d(F.pad(gray,(1,1,1,1),mode='replicate'),kernel)


def regions(image,target):
    d=derivatives(target);strength=d.square().sum(1,keepdim=True).sqrt()
    edge=strength>=strength.quantile(.7)
    discrepancy=(derivatives(image)-d).abs().mean(1,keepdim=True)
    keep=edge & (discrepancy<=discrepancy[edge].median())
    corruption=(image-target).abs().mean(1,keepdim=True)
    return dict(keep=keep,flat=strength<=strength.quantile(.3),affected=corruption>=corruption.quantile(.7))


def metrics(pred,target,masks):
    pred=pred.float().clamp(0,1)
    mse=(pred-target).square().mean()
    def masked(value,mask):return float(value[mask].mean()) if mask.any() else None
    return dict(psnr=float(-10*mse.clamp_min(1e-12).log10()),
        keep_gradient_mae=masked((derivatives(pred)-derivatives(target)).abs().mean(1,keepdim=True),masks['keep']),
        affected_pixel_mse=masked((pred-target).square().mean(1,keepdim=True),masks['affected']),
        flat_pixel_mse=masked((pred-target).square().mean(1,keepdim=True),masks['flat']))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cfg=json.loads(args.config.read_text())
    if args.output.exists():raise FileExistsError(args.output)
    saved=torch.load(args.ckpt,map_location='cpu',weights_only=False)
    checkpoint_sha256=file_digest(args.ckpt)
    epoch=int(saved['epoch'])+1
    state={k.removeprefix('net.'):v for k,v in saved['state_dict'].items()}
    source_state=load_model_weights(Path(cfg['init_ckpt']))
    torch.manual_seed(cfg['seed'])
    initial=AdaIR(configuration='joint_band_recovery_v2_'+cfg['arm'],source_state=source_state).eval()
    net=AdaIR(configuration='joint_band_recovery_v2_'+cfg['arm']).eval()
    net.load_state_dict(state,strict=True)
    source=Source().eval();source.load_state_dict(source_state,strict=True)
    movement={}
    initial_parameters=dict(initial.named_parameters())
    for name,parameter in net.named_parameters():
        if name.startswith(('fre1.','fre2.','fre3.')) and name.endswith(('core.qk.weight','core.matching.0.weight','core.condition_qk.weight','guide.embed.0.weight','core.outputs.0.weight')):
            before=initial_parameters[name]
            movement[name]=dict(initial_norm=float(before.norm()),current_norm=float(parameter.norm()),
                delta_norm=float((parameter-before).norm()),
                relative_change=float((parameter-before).norm()/before.norm()) if before.norm()>1e-12 else None)
    adam={}
    if saved.get('optimizer_states'):
        optim=saved['optimizer_states'][0]
        groups=optimizer_groups(net,cfg['backbone_lr'],cfg['retained_lr'],cfg['new_lr'])
        names={id(p):n for n,p in net.named_parameters()}
        for group,record in zip(groups,optim['param_groups']):
            if len(group['params'])!=len(record['params']):raise RuntimeError('Optimizer group mismatch')
            for parameter,index in zip(group['params'],record['params']):
                name=names[id(parameter)]
                if name not in movement:continue
                moment=optim['state'][index];step=int(moment['step'])
                b1,b2=record['betas'];eps=record['eps'];lr=record['lr']
                estimated=lr*(moment['exp_avg']/(1-b1**step))/((moment['exp_avg_sq']/(1-b2**step)).sqrt()+eps)
                estimated+=lr*record['weight_decay']*parameter
                adam[name]=dict(step=step,lr=lr,estimated_next_update_norm=float(estimated.norm()),
                    estimated_relative_update=float(estimated.norm()/parameter.norm().clamp_min(1e-12)))
    del initial,initial_parameters,saved,state,source_state
    capture={'enabled':False,'stats':{}}
    for level in (1,2,3):
        core=getattr(net,f'fre{level}').core
        old=core._attend
        def wrapped(q,k,v,shift,cq=None,ck=None,*,core=core,old=old,level=level):
            out=old(q,k,v,shift,cq,ck)
            if capture['enabled'] and shift==0:
                capture['stats'][f'fre{level}']=attention_probe(core,q,k,v,cq,ck)
            return out
        core._attend=wrapped
    _,val=datasets(cfg)
    chosen=[];counts=defaultdict(int)
    for i,item in enumerate(val.base.sample_ids):
        task=item['de_type']
        if task in (1,3) and counts[task]<args.per_task:
            counts[task]+=1;chosen.append(i)
    if dict(counts)!={1:args.per_task,3:args.per_task}:raise RuntimeError('Missing diagnostic samples')
    rows=[];probes=[];start=time.monotonic()
    modes=[('native','native',(1,2,3)),('uniform_all','uniform_attention',(1,2,3)),
        ('no_condition_all','no_condition',(1,2,3)),('off_all','off',(1,2,3))]
    modes += [(f'{mode}_fre{i}',mode,(i,)) for mode in ('uniform_attention','off') for i in (1,2,3)]
    for index in chosen:
        metadata,image,target=val[index];image,target=image[None],target[None]
        masks=regions(image,target);base=metrics(source(image),target,masks)
        native=None
        for label,mode,levels in modes:
            net.set_intervention(mode,levels)
            capture['enabled']=label=='native';capture['stats']={}
            prediction=net(image)
            if not torch.isfinite(prediction).all():raise RuntimeError('Nonfinite output')
            measured=metrics(prediction,target,masks)
            if native is None:native=measured
            row=dict(task=TASK_NAMES[int(metadata[1])],image=metadata[0],dataset_index=index,mode=label,
                **measured,delta_native=measured['psnr']-native['psnr'],delta_source=measured['psnr']-base['psnr'])
            rows.append(row)
            if label=='native':
                row['source_metrics']=base
                probes.append(dict(task=row['task'],image=row['image'],scales=capture['stats']))
        print('CPU DIAG',len(probes),'/',len(chosen),'elapsed',round(time.monotonic()-start,1),flush=True)
    groups=defaultdict(list)
    for row in rows:groups[(row['task'],row['mode'])].append(row)
    summary=[]
    for (task,mode),values in groups.items():
        summary.append(dict(task=task,mode=mode,count=len(values),**{k:statistics.mean(r[k] for r in values)
            for k in ('psnr','delta_native','delta_source','keep_gradient_mae','affected_pixel_mse','flat_pixel_mse')}))
    report=dict(probe_version=2,checkpoint=str(args.ckpt),checkpoint_sha256=checkpoint_sha256,epoch=epoch,
        optimizer_updates=0,device='cpu',elapsed_seconds=time.monotonic()-start,
        parameter_movement=movement,adam_snapshot=adam,attention_probes=probes,summary=summary,per_image=rows,
        limitations=['Fixed small validation subset, NOT full validation or public test',
          'GT region proxies are not semantic rain/texture labels',
          'Inference interventions are sensitivity tests, not trained causal ablations',
          'Gradient norms and Adam snapshot cannot establish multi-task gradient conflict',
          'Attention statistics sample <=8 unshifted windows per stage'])
    atomic_json(args.output,report)
    print('REPORT',args.output,flush=True)
    for row in summary:print(json.dumps(row),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--ckpt',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--per-task',type=int,default=2)
    args=p.parse_args()
    if args.per_task<1:raise ValueError('Positive per-task count required')
    run(args)
