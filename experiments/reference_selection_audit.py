"""Frozen restoration-reference and shared-gradient diagnostics, no training.

Reference interventions use held-out TRAINING scenes. Gradients use separate
training scenes. Clean-assisted relations/candidate searches are diagnostic
oracles, not deployable methods, benchmark scores or performance bounds.
"""
import argparse
from collections import Counter,defaultdict
from contextlib import contextmanager
from datetime import datetime
import itertools
import json
import math
from pathlib import Path
import time
from types import MethodType
from zoneinfo import ZoneInfo

import torch
import torch.nn.functional as F

from evaluate_experiment import clean_state_dict
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.spatial_path_audit import (build_datasets,gradient_plan,select_indices,
    sample_record,state_digest,write_csv,cosine,bootstrap_mean)
from experiments.structure_matching.model import AdaIR,PREFIX
from experiments.structure_matching.operators import clean_relations,local_log_prob,valid_neighbours,neighbours,relation_loss
from experiments.structure_matching.train import region_errors
from utils.dataset_utils import TASK_NAMES,task_sampling_probabilities
from utils.evaluation_progress import atomic_json,file_digest

ROOT=Path(__file__).resolve().parents[1]
DEFAULTS=[ROOT/'experiment_checkpoints'/f'structure-matching-v1-{arm}-40-seed20261013' /
          f'best-balanced-016-{score}.ckpt' for arm,score in [('match','0.0985'),('supervised','0.0955')]]
MODES=('native','bypass','uniform','clean_model_relations','clean_descriptor_relations')


def descriptors(clean,size):
    """Normalized RGB contrast patches, used only to quantify reference quality."""
    value=F.interpolate(clean.float(),size=size,mode='bilinear',align_corners=False)
    b,c,h,w=value.shape
    patches=F.unfold(F.pad(value,(1,1,1,1),mode='replicate'),3).view(b,c,9,h,w)
    centered=(patches-patches.mean(2,keepdim=True)).flatten(1,2)
    return F.normalize(centered,dim=1,eps=.03)


def candidate_report(q,k,clean,queries=256,seed=0):
    """Expand candidates at fixed sampled queries; GT scoring is a proxy.

    Compare candidates in the SAME descriptor space. Improvements from GT
    selection do not establish that a learned selector can find them or that
    those features will improve restoration.
    """
    if q.shape[0]!=1:raise ValueError('Candidate audit needs batch one')
    h,w=q.shape[-2:];n=h*w
    desc=descriptors(clean,(h,w))[0].flatten(1).T
    flat_clean=F.interpolate(clean.float(),size=(h,w),mode='bilinear',align_corners=False)[0].flatten(1).T
    qs=F.normalize(q[0].float().flatten(1).T,dim=1)
    ks=F.normalize(k[0].float().flatten(1).T,dim=1)
    generator=torch.Generator().manual_seed(seed)
    chosen=torch.randperm(n,generator=generator)[:min(queries,n)].to(q.device)
    # Shared anchor pool covers the whole feature map, unlike a 5x5 window.
    stride=max(1,min(h,w)//12)
    anchors=torch.tensor([y*w+x for y in range(0,h,stride) for x in range(0,w,stride)],device=q.device)
    results=[]
    for p in chosen.tolist():
        y,x=divmod(p,w)
        local=[];expanded=[]
        for dilation in (1,2,4,8):
            for dy,dx in itertools.product(range(-2,3),repeat=2):
                yy,xx=y+dy*dilation,x+dx*dilation
                if (dy or dx) and 0<=yy<h and 0<=xx<w:
                    expanded.append(yy*w+xx)
                    if dilation==1:local.append(yy*w+xx)
        local=torch.tensor(sorted(set(local)),device=q.device)
        broad=torch.tensor(sorted(set(expanded+anchors.tolist())-{p}),device=q.device)
        def assess(indices):
            structure=(desc[indices]-desc[p]).square().mean(1)
            weights=(ks[indices]@qs[p]*5).softmax(0)
            best=structure.argmin()
            selected=(ks[indices]@qs[p]).argmax()
            rgb=(flat_clean[indices]-flat_clean[p]).square().mean(1)
            return dict(learned_weighted_structure=float((weights*structure).sum()),
                learned_top1_structure=float(structure[selected]),
                uniform_structure=float(structure.mean()),oracle_structure=float(structure[best]),
                learned_top1_clean_rgb_mse=float(rgb[selected]),oracle_clean_rgb_mse=float(rgb[best]),
                candidates=len(indices))
        a,b=assess(local),assess(broad)
        results.append({**{f'local_{key}':value for key,value in a.items()},
                        **{f'broad_{key}':value for key,value in b.items()}})
    return {key:sum(r[key] for r in results)/len(results) for key in results[0]}


@contextmanager
def capture_local(layer):
    captured={}
    def capture(module,args,output):
        low,high,gated=args
        captured.update(low=low.detach(),high=high.detach(),gated=gated.detach(),output=output.detach())
    hook=layer.register_forward_hook(capture)
    try:yield captured
    finally:hook.remove()


@contextmanager
def override_local(layer,mode,weights=None):
    if mode=='native':yield;return
    had='forward' in layer.__dict__;old=layer.forward
    def forward(self,low,high,gated):
        if mode=='bypass':return gated
        value=self.value(high)
        attention=weights
        if mode=='uniform':
            attention=valid_neighbours(value).float()
            attention=attention/attention.sum(1,keepdim=True)
        if attention is None:raise ValueError('Missing oracle attention')
        aggregate=(attention.unsqueeze(1).to(value.dtype)*neighbours(value)).sum(2)
        residual=self.output(torch.cat((self.current(gated),aggregate),1))
        return gated+self.gamma*residual
    layer.forward=MethodType(forward,layer)
    try:yield
    finally:
        if had:layer.forward=old
        else:del layer.forward


def metrics(prediction,clean,degraded):
    value=prediction.float().clamp(0,1)
    result=dict(psnr=float(-10*(value-clean).square().mean().clamp_min(1e-12).log10()))
    for key,(measurement,valid) in region_errors(value,clean,degraded).items():
        result[key]=float(measurement[valid].mean()) if valid.any() else None
    return result


@torch.no_grad()
def audit_references(model,dataset,indices,args,output):
    layer=model.fre3.frequency_refine.local
    if layer.mode=='conv':raise ValueError('Reference selection needs a match/supervised checkpoint')
    rows=[];candidates=[];samples=[]
    for position,index in enumerate(indices):
        metadata,image,clean=dataset[index]
        image,clean=image[None].to(args.device),clean[None].to(args.device)
        record=sample_record(dataset,index,image[0].cpu(),clean[0].cpu())
        samples.append(record)
        with capture_local(layer) as noisy:
            native=model(image)
        with capture_local(layer) as pristine:
            model(clean)
        matching=layer.matching(torch.cat((noisy['low'],noisy['high']),1))
        q,k=layer.q(matching),layer.k(matching)
        candidates.append(dict(task=record['task'],scene=record['scene'],
            **candidate_report(q,k,clean,args.queries,args.sample_seed+index)))
        condition=layer.matching(torch.cat((pristine['low'],pristine['high']),1))
        oracle_model=local_log_prob(layer.q(condition),layer.k(condition)).exp()
        oracle_descriptor=clean_relations(clean,noisy['low'].shape[-2:])
        base=metrics(native,clean,image)
        reference=noisy['gated'].float().norm()
        contribution=float((noisy['output'].float()-noisy['gated'].float()).norm()/reference.clamp_min(1e-12))
        for mode in MODES:
            if mode=='native':restored=native
            else:
                weights=oracle_model if mode=='clean_model_relations' else oracle_descriptor
                with override_local(layer,mode,weights):restored=model(image)
            values=metrics(restored,clean,image)
            rows.append(dict(task=record['task'],scene=record['scene'],mode=mode,
                delta_psnr=values['psnr']-base['psnr'],output_change_rms=float((restored-native).square().mean().sqrt()),
                actual_local_residual_relative_l2=contribution,**values))
        write_csv(output/'reference_images.csv',rows)
        write_csv(output/'candidate_images.csv',candidates)
        atomic_json(output/'reference_samples.json',samples)
        print(f'References {model.structure_arm}: {position+1}/{len(indices)} {record["task"]}',flush=True)
    summary=[]
    for task in sorted(set(r['task'] for r in rows)):
        for mode in MODES:
            records=[r for r in rows if r['task']==task and r['mode']==mode]
            estimate=bootstrap_mean([r['delta_psnr'] for r in records],[r['scene'] for r in records],
                                    args.bootstrap,args.sample_seed)
            summary.append(dict(task=task,mode=mode,count=len(records),**estimate,
                mean_output_change_rms=sum(r['output_change_rms'] for r in records)/len(records),
                mean_actual_local_residual_relative_l2=sum(r['actual_local_residual_relative_l2'] for r in records)/len(records)))
    return dict(interventions=summary,candidates=[dict(task=task,count=len(records),
        **{k:sum(r[k] for r in records)/len(records) for k in records[0] if k not in ('task','scene')})
        for task in sorted(set(r['task'] for r in candidates))
        for records in [[r for r in candidates if r['task']==task]]])


def group_name(name):
    if name.startswith(PREFIX):return 'local_correction'
    if name.startswith('fre3.'):return 'fre3_shared'
    if name.startswith(('down3_4.','latent.')):return 'latent'
    if name.startswith(('decoder_level1.','refinement.','output.')):return 'decoder_tail'
    return None


def gradient_vectors(loss,parameters,retain_graph=False):
    grads=torch.autograd.grad(loss,[p for _,p in parameters],allow_unused=True,retain_graph=retain_graph)
    groups=defaultdict(list)
    for (name,p),grad in zip(parameters,grads):
        value=torch.zeros_like(p) if grad is None else grad
        if not torch.isfinite(value).all():raise RuntimeError(f'Nonfinite diagnostic gradient: {name}')
        groups[group_name(name)].append(value.detach().float().flatten().cpu())
    return {group:torch.cat(values) for group,values in groups.items()}


def audit_gradients(model,dataset,args,output):
    plan=gradient_plan(dataset,list(TASK_NAMES),args.gradient_rounds,args.gradient_batch_size,args.sample_seed)
    parameters=[]
    for name,p in model.named_parameters():
        p.requires_grad_(group_name(name) is not None)
        if p.requires_grad:parameters.append((name,p))
    probabilities=task_sampling_probabilities(Counter(s['de_type'] for s in dataset.sample_ids),'original_profile')
    norms=[];pairs=[];aux_rows=[];direction=[];samples=[]
    for round_id in range(args.gradient_rounds):
        vectors={}
        for entry in [e for e in plan if e['round']==round_id]:
            data=[dataset[tuple(key)] for key in entry['keys']]
            images=torch.stack([r[1] for r in data]).to(args.device)
            targets=torch.stack([r[2] for r in data]).to(args.device)
            task=entry['task'];tid={name:i for i,name in TASK_NAMES.items()}[task]
            for key,r in zip(entry['keys'],data):
                samples.append(sample_record(dataset,key[0],r[1],r[2],round=round_id,
                                              draw_key=list(key)))
            prediction,relations=model(images,return_relations=True)
            rec=F.l1_loss(prediction.float(),targets.float())
            supervised=model.structure_arm=='supervised' and tid<=3
            vectors[tid]=gradient_vectors(rec,parameters,retain_graph=supervised)
            if supervised:
                aux=relation_loss(relations,targets,torch.full((len(images),),tid,device=args.device))
                auxiliary=gradient_vectors(aux,parameters)
                for group,g in vectors[tid].items():
                    a=auxiliary[group]*.001
                    aux_rows.append(dict(round=round_id,task=task,group=group,auxiliary_weight=.001,
                        reconstruction_norm=float(g.norm()),weighted_auxiliary_norm=float(a.norm()),
                        aux_to_reconstruction=float(a.norm()/g.norm()) if g.norm()>0 else None,
                        cosine=cosine(g,a)))
            for group,g in vectors[tid].items():
                norms.append(dict(round=round_id,task=task,group=group,loss=float(rec.detach()),
                                  norm=float(g.norm()),rms=float(g.square().mean().sqrt()),parameters=g.numel()))
            del prediction,relations,rec
            print(f'Gradients {model.structure_arm}: round {round_id+1}/{args.gradient_rounds} {task}',flush=True)
        for group in vectors[0]:
            families={'denoise':sum(vectors[t][group] for t in (0,1,2))/3,
                      **{TASK_NAMES[t]:vectors[t][group] for t in range(3,7)}}
            for (ta,ga),(tb,gb) in itertools.combinations(families.items(),2):
                pairs.append(dict(round=round_id,group=group,task_a=ta,task_b=tb,cosine=cosine(ga,gb)))
            joint=sum(probabilities[t]*vectors[t][group] for t in TASK_NAMES)
            for task,g in families.items():
                direction.append(dict(round=round_id,group=group,task=task,
                    cosine_with_sampling_weighted_joint=cosine(g,joint),
                    gradient_descent_directional_dot=float(g.double().dot(joint.double()))))
        write_csv(output/'gradient_norms.csv',norms);write_csv(output/'gradient_pairs.csv',pairs)
        write_csv(output/'gradient_joint.csv',direction);write_csv(output/'auxiliary_gradients.csv',aux_rows)
        atomic_json(output/'gradient_samples.json',samples)
    summaries=[]
    for group,ta,tb in sorted(set((r['group'],r['task_a'],r['task_b']) for r in pairs)):
        values=[r['cosine'] for r in pairs if (r['group'],r['task_a'],r['task_b'])==(group,ta,tb) and r['cosine'] is not None]
        summaries.append(dict(group=group,task_a=ta,task_b=tb,valid_rounds=len(values),
            mean_cosine=sum(values)/len(values) if values else None,
            negative_rounds=sum(v<0 for v in values)))
    return dict(pairs=summaries,sampling_probabilities=probabilities,
        scopes={group:sum(p.numel() for name,p in parameters if group_name(name)==group)
                for group in sorted(set(group_name(name) for name,_ in parameters))})


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpts',nargs='+',type=Path,default=DEFAULTS)
    p.add_argument('--output',type=Path,default=ROOT/'experiment_results/reference_selection_audit'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S'))
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--phase',choices=('all','references','gradients'),default='all')
    p.add_argument('--max-per-task',type=int,default=4)
    p.add_argument('--queries',type=int,default=128)
    p.add_argument('--gradient-rounds',type=int,default=3)
    p.add_argument('--gradient-batch-size',type=int,default=2)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--dry-run',action='store_true')
    return p


def main():
    args=parser().parse_args()
    if min(args.max_per_task,args.queries,args.gradient_rounds,args.gradient_batch_size,args.threads)<1:
        raise ValueError('Sample/round/thread counts must be positive')
    if args.bootstrap<0:raise ValueError('Invalid bootstrap count')
    args.seed,args.sample_seed,args.patch_size,args.validation_fraction=20261013,20261027,192,.1
    args.tasks=list(TASK_NAMES.values())
    for key in ('data_file_dir','denoise_dir','derain_dir','dehaze_dir','gopro_dir','enhance_dir'):setattr(args,key,None)
    if args.dry_run:
        print('Frozen checkpoints:',*[str(p) for p in args.ckpts],sep='\n')
        print('Reference holdout:',4*args.max_per_task,'images per checkpoint; 5 interventions each.')
        print('Gradients:',7*args.gradient_rounds,'batches per checkpoint; batch',args.gradient_batch_size)
        print('No training, inference or writes in dry run.');return
    if args.output.exists():raise FileExistsError('Choose a fresh output directory')
    if args.device=='cuda':
        ensure_gpu_idle()
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use --device cpu')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(args.threads)
    validation,training,_=build_datasets(args)
    indices=select_indices(validation.sample_ids,[0,1,2,3],args.max_per_task,args.sample_seed)
    args.output.mkdir(parents=True,exist_ok=False)
    atomic_json(args.output/'settings.json',dict(checkpoints=[str(p.resolve()) for p in args.ckpts],
        device=args.device,precision='FP32; TF32 disabled',patch_size=192,phase=args.phase,
        sample_seed=args.sample_seed,split_seed=args.seed,validation_fraction=.1,
        reference_images_per_task=args.max_per_task,queries=args.queries,
        gradient_rounds=args.gradient_rounds,gradient_batch_size=args.gradient_batch_size,
        code_sha256=file_digest(Path(__file__)),no_training=True,
        limitations=['Clean-assisted output interventions are not deployable scores or performance bounds.',
            'Candidate GT descriptor quality is a proxy; broader candidates are not a trained method.',
            'Raw gradient cosines are local diagnostics, not proof that PCGrad or task reweighting will help.',
            'Joint directional dot describes plain gradient descent, not the AdamW update.',
            'Holdout is checkpoint-selection data, not independent benchmark tests.']))
    for path in args.ckpts:
        cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        variant=cp['hyper_parameters']['model_variant'];arm=variant.removeprefix('cart_ablation_structure_matching_')
        if arm not in ('match','supervised'):raise ValueError('Expected native match or supervised checkpoint')
        model=AdaIR(configuration='structure_matching_'+arm).eval()
        model.load_state_dict(clean_state_dict(cp),strict=True)
        before=state_digest(model.state_dict());disk_sha=file_digest(path)
        epoch=cp['epoch']+1;del cp
        model=model.to(args.device).requires_grad_(False)
        output=args.output/f'{arm}-epoch{epoch}';output.mkdir()
        start=time.monotonic();result=dict(checkpoint=str(path.resolve()),checkpoint_sha256=disk_sha,epoch=epoch)
        if args.phase in ('all','references'):
            result['references']=audit_references(model,validation,indices,args,output)
            atomic_json(output/'reference_summary.json',result['references'])
        if args.phase in ('all','gradients'):
            result['gradients']=audit_gradients(model,training,args,output)
        result['state_unchanged']=state_digest(model.state_dict())==before
        result['checkpoint_unchanged']=file_digest(path)==disk_sha
        result['no_grad_accumulation']=all(p.grad is None for p in model.parameters())
        if not all(result[k] for k in ('state_unchanged','checkpoint_unchanged','no_grad_accumulation')):
            raise RuntimeError('Audit mutated a model/checkpoint or accumulated gradients')
        result['seconds']=time.monotonic()-start
        atomic_json(output/'summary.json',result)
        del model
        if args.device=='cuda':torch.cuda.empty_cache()
    atomic_json(args.output/'complete.json',dict(status='complete',no_training=True))
    print('Audit complete:',args.output,flush=True)


if __name__=='__main__':main()
