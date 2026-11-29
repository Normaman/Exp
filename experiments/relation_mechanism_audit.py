"""Robustness and actual QK-statistic audit of the frozen AFEM source.

No training. Optional BLIND centering probes only replace relations, not values.
Spatial-mean (DC) and centered (AC)
components decompose the SAME normalized channel-correlation matrix. These
are FEATURE statistics, not image semantic structure/degradation labels.
Robustness checks report ALL images, leave-one-out sensitivity, matched
controls and per-image joint improvements; they never select favorable images.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from experiments.frequency_interaction_audit import rms, write_csv
from experiments.relation_retention_audit import select_prior_samples
from experiments.stage_structure_audit import metrics
from experiments.relation_source_audit import record as output_record, summarize as summarize_outputs
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT=Path(__file__).resolve().parents[1]
SITES=tuple(f'{scale}.{part}' for scale in ('fre2','fre3')
            for part in ('channel_cross_l','channel_cross_h','channel_cross_agg'))


def robust_stats(values,scenes,bootstrap=5000):
    values=np.asarray(values,dtype=float)
    if not len(values) or not np.isfinite(values).all() or len(values)!=len(scenes):
        raise ValueError('Need finite paired values and matching scene identities')
    n=len(values);cut=int(n*.1);ordered=np.sort(values)
    loo=(values.sum()-values)/(n-1) if n>1 else np.array([])
    grouped=defaultdict(list)
    for scene,value in zip(scenes,values):grouped[scene].append(value)
    independent=np.array([np.mean(v) for v in grouped.values()])
    result=dict(images=n,independent_scenes=len(independent),mean=float(values.mean()),
        median=float(np.median(values)),trimmed_mean_10pct=float(ordered[cut:n-cut].mean()),
        win_fraction=float(np.mean(values>1e-6)),minimum=float(values.min()),maximum=float(values.max()),
        leave_one_out_min=float(loo.min()) if len(loo) else None,
        leave_one_out_max=float(loo.max()) if len(loo) else None,
        leave_largest_gain_out=float(np.delete(values,values.argmax()).mean()) if n>1 else None,
        ci95_low=None,ci95_high=None)
    if len(independent)>=3 and bootstrap:
        rng=np.random.default_rng(381)
        estimates=independent[rng.integers(len(independent),size=(bootstrap,len(independent)))].mean(1)
        result['ci95_low'],result['ci95_high']=(float(v) for v in np.quantile(estimates,[.025,.975]))
    return result


def robustness_report(rows,bootstrap=5000):
    groups=defaultdict(dict)
    for row in rows:
        key=(row['task'],row['sample'])
        if row['intervention'] in groups[key]:raise ValueError('Duplicate per-image condition')
        groups[key][row['intervention']]=row
    summaries,details=[],[]
    for task in sorted({key[0] for key in groups}):
        subset=[g for (t,_),g in groups.items() if t==task]
        proposals=sorted(k for k in subset[0] if k.startswith('clean_qk__fre3_gain'))
        proposals=['clean_qk__none',*proposals]
        for proposal in proposals:
            selected=[g[proposal] for g in subset]
            scenes=[r['scene'] for r in selected]
            summary=dict(task=task,proposal=proposal,vs_native=robust_stats(
                [r['delta_psnr'] for r in selected],scenes,bootstrap))
            controls=['native']
            if '__fre3_gain' in proposal:
                controls+=['clean_qk_shuffle__'+proposal.split('__',1)[1],
                           'native__'+proposal.split('__',1)[1],'clean_qk__none']
            else:controls+=['clean_qk_shuffle__none']
            summary['controls']={name:robust_stats(
                [g[proposal]['psnr']-g[name]['psnr'] for g in subset],scenes,bootstrap) for name in controls}
            structure_key=('region_near_clean_structure_mse' if task=='derain' else 'region_texture_gradient_mse')
            residual_key='region_rain_affected_mse' if task=='derain' else 'region_flat_mse'
            joint=[];structure_pct=[];residual_pct=[]
            for group in subset:
                row,base=group[proposal],group['native']
                sd=row.get(structure_key);rd=row.get(residual_key)
                valid=sd is not None and rd is not None and base.get(structure_key,0)>0 and base.get(residual_key,0)>0
                both=bool(valid and sd<base[structure_key] and rd<base[residual_key])
                sp=100*(sd/base[structure_key]-1) if valid else None
                rp=100*(rd/base[residual_key]-1) if valid else None
                joint.append(both and row['delta_psnr']>1e-6)
                if valid:structure_pct.append(sp);residual_pct.append(rp)
                details.append(dict(task=task,image=row['image'],sample=row['sample'],proposal=proposal,
                    delta_psnr=row['delta_psnr'],both_region_errors_improved=both,
                    psnr_and_both_regions_improved=joint[-1],structure_error_change_pct=sp,
                    residual_error_change_pct=rp,**{'psnr_vs_'+name:row['psnr']-group[name]['psnr'] for name in controls}))
            best=max(selected,key=lambda r:r['delta_psnr'])
            summary.update(largest_gain_image=best['image'],joint_improvement_images=int(sum(joint)),
                joint_improvement_fraction=float(np.mean(joint)),region_valid_images=len(structure_pct),
                median_structure_error_change_pct=float(np.median(structure_pct)) if structure_pct else None,
                median_residual_error_change_pct=float(np.median(residual_pct)) if residual_pct else None)
            summaries.append(summary)
    return dict(configurations=summaries,limitations=[
        'All images retained in primary results; leave-one-out and trimming are sensitivity checks, NOT new evaluation subsets',
        'Same exploratory validation data and tested gains; CIs not multiplicity corrected',
        'GT-assisted QK is not a deployable method; error-region masks are proxies']),details


@contextmanager
def capture_projections(model,sites,include_values=False):
    if model.training:raise ValueError('Require eval()')
    handles,cache=[],{site:{} for site in sites}
    try:
        for site in sites:
            module=model.get_submodule(site)
            def q_hook(m,i,o,site=site):
                if 'q' in cache[site]:raise RuntimeError('Repeated site call')
                cache[site]['q']=o.detach().clone()
            def kv_hook(m,i,o,site=site):
                if 'k' in cache[site]:raise RuntimeError('Repeated site call')
                k,v=o.chunk(2,1);cache[site]['k']=k.detach().clone()
                if include_values:cache[site]['v']=v.detach().clone()
            handles.append(module.q_dwconv.register_forward_hook(q_hook))
            handles.append(module.kv_dwconv.register_forward_hook(kv_hook))
            if include_values and site.endswith('.channel_cross_agg'):
                def inputs_hook(m,i,site=site):cache[site]['current']=i[0].detach().clone()
                def output_hook(m,i,o,site=site):cache[site]['projected_output']=o.detach().clone()
                def fre_hook(m,i,o,site=site):cache[site]['fre_output']=o.detach().clone()
                handles.append(module.register_forward_pre_hook(inputs_hook))
                handles.append(module.register_forward_hook(output_hook))
                handles.append(model.get_submodule(site.split('.')[0]).register_forward_hook(fre_hook))
        yield cache
        for site,value in cache.items():
            expected={'q','k','v'} if include_values else {'q','k'}
            if include_values and site.endswith('.channel_cross_agg'):
                expected=expected|{'current','projected_output','fre_output'}
            if set(value)!=expected:raise RuntimeError('Missing Q/K/V/branch capture')
    finally:
        for handle in reversed(handles):handle.remove()


def relation_statistics(native,clean,heads,temperature):
    q,k,v=(native[key].float() for key in ('q','k','v'))
    b,c,h,w=q.shape;n=h*w
    if c%heads or k.shape!=q.shape or v.shape!=q.shape:raise ValueError('Incompatible Q/K/V')
    shape=lambda x:x.reshape(b,heads,c//heads,n)
    q,k=F.normalize(shape(q),dim=-1),F.normalize(shape(k),dim=-1)
    value=shape(v);mq,mk=q.mean(-1,keepdim=True),k.mean(-1,keepdim=True)
    dc=n*(mq@mk.transpose(-2,-1))
    ac=(q-mq)@(k-mk).transpose(-2,-1)
    corr=q@k.transpose(-2,-1);t=temperature.detach().float()
    attention=(corr*t).softmax(-1)
    dc_attention=(dc*t).softmax(-1)
    uniform=torch.full_like(attention,1/(c//heads))
    cq,ck=(F.normalize(shape(clean[key].float()),dim=-1) for key in ('q','k'))
    clean_attention=((cq@ck.transpose(-2,-1))*t).softmax(-1)
    native_payload=attention@value;clean_payload=clean_attention@value
    l1=lambda a,b:(a-b).abs().sum(-1).mean()
    relative=lambda a,b:rms(a-b)/rms(b).clamp_min(1e-12)
    return dict(channels_per_head=c//heads,positions=n,
        dc_ac_reconstruction_max_abs=float((dc+ac-corr).abs().max()),
        ac_component_norm_balance=float(rms(ac)/(rms(ac)+rms(dc)).clamp_min(1e-12)),
        dc_component_to_total_norm=float(rms(dc)/rms(corr).clamp_min(1e-12)),
        attention_normalized_entropy=float(-(attention*attention.clamp_min(1e-30).log()).sum(-1).mean()/math.log(max(2,c//heads))),
        attention_row_max=float(attention.max(-1).values.mean()),
        attention_vs_uniform_row_l1=float(l1(attention,uniform)),
        attention_vs_dc_only_row_l1=float(l1(attention,dc_attention)),
        clean_vs_native_attention_row_l1=float(l1(clean_attention,attention)),
        clean_vs_native_payload_relative_rms=float(relative(clean_payload,native_payload)),
        value_spatial_variation_ratio=float(rms(value-value.mean(-1,keepdim=True))/rms(value).clamp_min(1e-12)),
        value_channel_variation_ratio=float(rms(value-value.mean(-2,keepdim=True))/rms(value).clamp_min(1e-12)))


def branch_statistics(native,clean,module,fre):
    """Actual scaled payloads, NOT parameter size as a proxy for influence.

    Norm ratios are NOT independent percentages: frequency/skip terms may
    cancel. No claim about final restoration importance follows from norm alone.
    """
    b,c,h,w=native['v'].shape;heads=module.num_head
    reshape=lambda x:x.float().reshape(b,heads,c//heads,h*w)
    value=reshape(native['v'])
    def project(q,k):
        q,k=F.normalize(reshape(q),dim=-1),F.normalize(reshape(k),dim=-1)
        a=((q@k.transpose(-2,-1))*module.temperature.float()).softmax(-1)
        return module.project_out((a@value).reshape(b,c,h,w))
    ca=project(native['q'],native['k'])
    changed=project(clean['q'],clean['k'])
    frequency=native['projected_output']*fre.para1
    skip=native['current']*fre.para2
    norm=lambda x:rms(x).clamp_min(1e-12)
    return dict(frequency_branch_rms=float(rms(frequency)),skip_branch_rms=float(rms(skip)),
        frequency_to_skip_rms=float(rms(frequency)/norm(skip)),
        frequency_to_fre_output_rms=float(rms(frequency)/norm(native['fre_output'])),
        current_to_fre_output_rms=float(rms(native['current'])/norm(native['fre_output'])),
        clean_ca_delta_to_fre_output_rms=float(rms((changed-ca)*fre.para1)/norm(native['fre_output'])),
        projection_reconstruction_relative_error=float(rms(ca-native['projected_output'])/norm(native['projected_output'])),
        fre_sum_reconstruction_relative_error=float(rms(frequency+skip-native['fre_output'])/norm(native['fre_output'])))


def center_conditions():
    cases=[dict(name='native',family='centering',mode='native',targets=[],beta=0.)]
    for targets in (['fre2'],['fre3'],['fre2','fre3']):
        for beta in (.25,1.):
            for mode in ('center','center_shuffle','uniform'):
                cases.append(dict(name='+'.join(targets)+f'__{mode}_mix{beta:g}',
                    family='centering',mode=mode,targets=targets,beta=beta))
    return cases


@contextmanager
def center_intervention(model,condition):
    """BLIND API: takes no clean features/images or auxiliary teacher input."""
    if model.training or not 0<=condition['beta']<=1:raise ValueError('Need eval and valid mixture')
    with ExitStack() as stack:
        for target in condition['targets']:
            if target not in ('fre2','fre3'):raise ValueError('Unknown centering site')
            def replace(module,inputs,native):
                beta=condition['beta']
                if beta==0:return native
                q=module.q_dwconv(module.q(inputs[0]))
                k,v=module.kv_dwconv(module.kv(inputs[1])).chunk(2,1)
                b,c,h,w=v.shape;heads=module.num_head
                shape=lambda x:x.float().reshape(b,heads,c//heads,h*w)
                q,k,value=shape(q),shape(k),shape(v)
                q,k=q-q.mean(-1,keepdim=True),k-k.mean(-1,keepdim=True)
                if condition['mode']=='center_shuffle':
                    k=k.reshape(b,heads,c//heads,h,w).roll((max(1,h//2),max(1,w//3)),(-2,-1)).flatten(-2)
                elif condition['mode'] not in ('center','uniform'):
                    raise ValueError('Unknown centering mode')
                q,k=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
                logits=(q@k.transpose(-2,-1))*module.temperature.float()
                if condition['mode']=='uniform':logits=torch.zeros_like(logits)
                changed=module.project_out((logits.softmax(-1)@value).reshape(b,c,h,w))
                return changed if beta==1 else native+beta*(changed-native)
            handle=model.get_submodule(target+'.channel_cross_agg').register_forward_hook(replace)
            stack.callback(handle.remove)
        yield


def summarize_sites(rows):
    groups=defaultdict(list)
    for row in rows:groups[row['task'],row['site']].append(row)
    result=[]
    for (task,site),group in sorted(groups.items()):
        row=dict(task=task,site=site,images=len(group))
        for key in group[0]:
            if key in ('task','site','image','sample'):continue
            values=[r[key] for r in group]
            row[key+'_mean']=float(np.mean(values));row[key+'_median']=float(np.median(values))
        result.append(row)
    return result


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'experiment_results/relation_retention_audit/afem26-fine-v1')
    p.add_argument('--output',type=Path,default=ROOT/'experiment_results/relation_mechanism_audit/afem26-center-v3')
    p.add_argument('--bootstrap',type=int,default=5000)
    p.add_argument('--sites',nargs='+',choices=SITES,default=list(SITES))
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--robustness-only',action='store_true')
    p.add_argument('--center-probes',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    return p


@torch.inference_mode()
def run(args):
    if args.bootstrap<0 or len(set(args.sites))!=len(args.sites):raise ValueError('Invalid bootstrap/sites')
    if args.dry_run:
        print(dict(input=str(args.input),output=str(args.output),sites=args.sites,no_training=True));return
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with (args.output.parent/('.'+args.output.name+'.lock')).open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError('Output has a running writer') from error
        return _run(args)


def _run(args):
    if args.output.exists() and not args.resume:raise FileExistsError('Use --resume or a fresh output')
    prior=json.loads((args.input/'settings.json').read_text())
    done=json.loads((args.input/'audit_complete.json').read_text())
    records=json.loads((args.input/'records.json').read_text())
    if (done['fingerprint']!=prior['fingerprint'] or records['fingerprint']!=prior['fingerprint'] or
        len(records['completed'])!=len(prior['samples']) or done['samples']!=len(prior['samples'])):
        raise ValueError('Need completed matching prior audit')
    settings=dict(version=3,input=str(args.input.resolve()),input_fingerprint=prior['fingerprint'],
        input_records_sha256=file_digest(args.input/'records.json'),audit_sha256=file_digest(__file__),
        sites=args.sites,device=args.device,bootstrap=args.bootstrap,robustness_only=args.robustness_only,
        center_probes=center_conditions() if args.center_probes else [],
        no_training=True,diagnostic_only=True,
        note='DC means FEATURE spatial means; AC means centered feature correlation. Neither is a semantic image label.')
    settings['fingerprint']=protocol_digest(settings)
    path=args.output/'settings.json'
    if args.output.exists():
        if not path.is_file() or json.loads(path.read_text())!=settings:raise RuntimeError('Audit recipe changed')
    else:args.output.mkdir(parents=True);atomic_json(path,settings)
    report,details=robustness_report(records['records'],args.bootstrap)
    atomic_json(args.output/'robustness.json',report)
    write_csv(args.output/'per_image_robustness.csv',details)
    if args.robustness_only:
        atomic_json(args.output/'audit_complete.json',dict(fingerprint=settings['fingerprint'],robustness_only=True));return
    from evaluate_experiment import clean_state_dict
    from experiments.adair_skip_matching.runtime import inspect_source,load_payload,source_digest
    from experiments.bottleneck_afem.model import AdaIR
    from experiments.multiscale_tksa.data import FiveTaskDataset
    from experiments.star_encoder.data import dataset_args
    from experiments.star_encoder.runtime import training_data_digest
    from utils.dataset_utils import TASK_NAMES
    if args.device=='cuda':
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    _,_,digest=inspect_source(Path(prior['checkpoint']))
    if digest!=prior['checkpoint_sha256'] or source_digest()!=prior['source_digest']:
        raise RuntimeError('Source checkpoint/code differs from prior audit')
    if file_digest(ROOT/'experiments/relation_retention_audit.py')!=prior['audit_sha256']:
        raise RuntimeError('Prior intervention implementation changed')
    source_prior=json.loads((Path(prior['source_audit'])/'settings.json').read_text())
    if training_data_digest()!=source_prior['training_data_sha256']:raise RuntimeError('Dataset changed')
    seed=prior['seed'];torch.set_num_threads(2);torch.manual_seed(seed)
    np.random.seed(seed%(2**32));random.seed(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    data=FiveTaskDataset(dataset_args(dict(seed=seed,source_epoch=0),'validation',prior['patch_size']))
    tasks=list(dict.fromkeys(TASK_NAMES[s['de_type']] for s in prior['samples']))
    indices=select_prior_samples(data,prior,tasks,0)
    net=AdaIR(configuration='bottleneck_afem_rfem_afem').eval().requires_grad_(False)
    net.load_state_dict(clean_state_dict(load_payload(prior['checkpoint'])),strict=True);net.to(args.device)
    native_records={(r['task'],r['image']):r for r in records['records'] if r['intervention']=='native'}
    path=args.output/'site_records.json'
    stored=(json.loads(path.read_text()) if path.exists() else
            dict(fingerprint=settings['fingerprint'],records=[],probe_records=[],completed=[]))
    if stored.get('fingerprint')!=settings['fingerprint']:raise RuntimeError('Saved fingerprint mismatch')
    rows,completed=stored['records'],set(stored['completed'])
    probe_rows=stored.get('probe_records',[])
    if len(completed)!=len(stored['completed']) or not completed.issubset(indices):raise ValueError('Invalid completed samples')
    for index in completed:
        if sorted(r['site'] for r in rows if r['sample']==index)!=sorted(args.sites):raise ValueError('Partial/duplicate sample')
        if sorted(r['intervention'] for r in probe_rows if r['sample']==index)!=sorted(
                c['name'] for c in settings['center_probes']):raise ValueError('Partial/duplicate probe sample')
    if any(r['sample'] not in completed for r in rows):raise ValueError('Uncommitted saved sample')
    if any(r['sample'] not in completed for r in probe_rows):raise ValueError('Uncommitted probe sample')
    for position,index in enumerate(indices):
        if index in completed:continue
        sample=data.sample_ids[index];task=TASK_NAMES[sample['de_type']]
        _,x,y=data[index];x,y=x[None].to(args.device),y[None].to(args.device)
        ref=native_records[task,str(sample['clean_id'])]
        if hashlib.sha256(x.cpu().numpy().tobytes()+y.cpu().numpy().tobytes()).hexdigest()!=ref['pixels_sha256']:
            raise ValueError('Input pixels/crop/noise changed')
        with capture_projections(net,args.sites) as clean:net(y)
        with capture_projections(net,args.sites,True) as native:prediction=net(x).float()
        baseline=metrics(x,y,prediction)
        if abs(baseline['psnr']-ref['psnr'])>2e-4:raise RuntimeError('Native prediction changed')
        for site in args.sites:
            module=net.get_submodule(site)
            stats=relation_statistics(native[site],clean[site],module.num_head,module.temperature)
            if site.endswith('.channel_cross_agg'):
                stats.update(branch_statistics(native[site],clean[site],module,net.get_submodule(site.split('.')[0])))
            rows.append(dict(task=task,site=site,sample=index,image=str(sample['clean_id']),**stats))
        if args.center_probes:
            from experiments.invariant_encoder.metrics import region_errors
            baseline.update({'region_'+key:total/count for key,(total,count) in
                region_errors(prediction.clamp(0,1),y,x,sample['de_type']).items()})
            prefix=dict(carrier='AFEM_source',task=task,task_id=sample['de_type'],sample=index,
                scene=ref['scene'],image=str(sample['clean_id']))
            for condition in settings['center_probes']:
                if condition['mode']=='native':changed=prediction
                else:
                    with center_intervention(net,condition):changed=net(x).float()
                probe_rows.append(output_record(prefix,condition,x,y,changed,prediction,baseline))
        completed.add(index)
        atomic_json(path,dict(fingerprint=settings['fingerprint'],records=rows,probe_records=probe_rows,completed=sorted(completed)))
        write_csv(args.output/'per_site_metrics.csv',rows)
        write_csv(args.output/'site_summary.csv',summarize_sites(rows))
        if args.center_probes:
            write_csv(args.output/'center_per_image_metrics.csv',probe_rows)
            summary=summarize_outputs(probe_rows,args.bootstrap)
            for item in summary:
                values=[r['delta_psnr'] for r in probe_rows if r['task']==item['task'] and r['intervention']==item['intervention']]
                item['median_delta_psnr']=float(np.median(values))
            write_csv(args.output/'center_summary.csv',summary)
        print(f'Relation mechanism {position+1}/{len(indices)} {task}',flush=True)
    atomic_json(args.output/'audit_complete.json',dict(fingerprint=settings['fingerprint'],samples=len(completed),
        sites=len(args.sites),center_probe_conditions=len(settings['center_probes']),no_training=True,diagnostic_only=True))
    print('Completed diagnostic ONLY: '+str(args.output),flush=True)


if __name__=='__main__':run(parser().parse_args())
