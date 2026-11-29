"""Paired upstream/downstream sensitivity, using FINAL RGB outputs only.

On the SAME samples as relation_source_audit, cross native/clean/shuffled fre2
QK with independent downstream-stage attenuations. The paired interaction is
(U+D - D) - (U - native), not simply U+D - native. No training, intermediate
RGB readouts, GT values, permanent module replacement, or checkpoint writes.
This measures inference sensitivity, NOT causal localization of information
loss or the achievable performance of a trained replacement.
"""
import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiments.relation_source_audit import (
    DEFAULT_SOURCE, capture_relations, intervention as relation_intervention,
    record, summarize,
)
from experiments.stage_structure_audit import metrics
from experiments.frequency_interaction_audit import rms, save_image, write_csv
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('decoder_level2','fre3','decoder_level1','refinement')
UPSTREAMS = ('native','clean_qk','clean_qk_shuffle')
ERROR_KEYS = ('region_near_clean_structure_mse','region_rain_affected_mse',
              'region_texture_mse','region_texture_gradient_mse')


def conditions(stages=STAGES, gains=(.5,.75)):
    result = []
    sites = [(None,1.)]+[(stage,gain) for stage in stages for gain in gains]
    for upstream in UPSTREAMS:
        for stage,gain in sites:
            suffix = 'none' if stage is None else f'{stage}_gain{gain:g}'
            name = 'native' if upstream=='native' and stage is None else f'{upstream}__{suffix}'
            result.append(dict(name=name,family='retention',mode=upstream,
                               upstream=upstream,downstream=stage,gain=gain))
    return result


@contextmanager
def intervene(model, condition, clean_cache):
    if model.training:
        raise ValueError('Frozen audit requires eval()')
    stage, gain = condition['downstream'],condition['gain']
    if stage is not None and (stage not in STAGES or not math.isfinite(gain) or not 0<=gain<=1):
        raise ValueError('Unknown stage or invalid residual attenuation')
    diagnostics = []
    with ExitStack() as stack:
        if condition['upstream']!='native':
            if condition['upstream'] not in UPSTREAMS:
                raise ValueError('Unknown upstream relation source')
            stack.enter_context(relation_intervention(model,dict(family='channel',
                mode=condition['upstream'],targets=['fre2']),clean_cache))
        if stage is not None:
            entry = {}
            layers = model.get_submodule(stage)
            if stage!='fre3':
                # AFEM._stage iterates individual blocks: Sequential hooks do
                # NOT execute. Capture the first block's input and change the
                # last block's output to attenuate the ACTUAL whole stage.
                if not len(layers):raise ValueError('Empty stage')
                def capture_input(module,inputs):
                    entry['input']=inputs[0].clone()
                handle=layers[0].register_forward_pre_hook(capture_input)
                stack.callback(handle.remove)
            def attenuate(module,inputs,output):
                # A whole Fre block has (RGB,decoder) inputs and a decoder
                # output. Its input/output interpolation is NOT equivalent to
                # zeroing one para1/para2 coefficient inside the Fre module.
                previous = inputs[1] if stage=='fre3' else entry['input']
                if output.shape!=previous.shape:
                    raise ValueError('Cannot attenuate a shape-changing stage')
                diagnostics.append(dict(stage=stage,gain=gain,
                    update_rms=float(rms(output-previous)),
                    relative_update_rms=float(rms(output-previous)/rms(previous).clamp_min(1e-12))))
                return output if gain==1 else previous+gain*(output-previous)
            handle = (layers if stage=='fre3' else layers[-1]).register_forward_hook(attenuate)
            stack.callback(handle.remove)
        yield diagnostics
        if stage is not None and len(diagnostics)!=1:
            raise RuntimeError('Requested stage attenuation did not execute exactly once')


def paired_effects(rows):
    """Raw per-sample effects; negative ERROR interactions mean less harm."""
    groups = {}
    for row in rows:
        groups.setdefault((row['task'],row['sample']),{})[(row['upstream'],row['downstream'],row['gain'])] = row
    result = []
    for group in groups.values():
        native = group['native',None,1.]
        for (upstream,stage,gain),combined in group.items():
            if upstream=='native' or stage is None:
                continue
            up,down = group[upstream,None,1.],group['native',stage,gain]
            item = dict(task=combined['task'],sample=combined['sample'],scene=combined['scene'],
                image=combined['image'],upstream=upstream,downstream=stage,gain=gain)
            for metric in ('psnr','ssim',*ERROR_KEYS):
                if any(row.get(metric) is None for row in (native,up,down,combined)):
                    continue
                full = up[metric]-native[metric]
                attenuated = combined[metric]-down[metric]
                item['upstream_full_'+metric] = full
                item['upstream_attenuated_'+metric] = attenuated
                item['interaction_'+metric] = attenuated-full
                item['combined_delta_'+metric] = combined[metric]-native[metric]
            result.append(item)
    return result


def summarize_effects(rows, bootstrap=500):
    groups = {}
    for row in rows:
        groups.setdefault((row['task'],row['upstream'],row['downstream'],row['gain']),[]).append(row)
    result = []
    for (task,upstream,stage,gain),group in sorted(groups.items()):
        item = dict(task=task,upstream=upstream,downstream=stage,gain=gain,images=len(group))
        for key in sorted({k for row in group for k in row if k.startswith(
                ('upstream_full_','upstream_attenuated_','interaction_','combined_delta_'))}):
            values = [r[key] for r in group if key in r]
            item[key] = float(np.mean(values))
            if key=='interaction_psnr':
                item['median_interaction_psnr'] = float(np.median(values))
                item['positive_interaction_fraction'] = float(np.mean(np.array(values)>1e-6))
                scenes = {}
                for row in group:
                    scenes.setdefault(row['scene'],[]).append(row[key])
                independent = np.array([np.mean(v) for v in scenes.values()])
                item['independent_scenes'] = len(independent)
                item['interaction_psnr_ci95_low'] = item['interaction_psnr_ci95_high'] = None
                if len(independent)>=3 and bootstrap:
                    rng = np.random.default_rng(381)
                    estimates = independent[rng.integers(len(independent),size=(bootstrap,len(independent)))].mean(1)
                    item['interaction_psnr_ci95_low'],item['interaction_psnr_ci95_high'] = (
                        float(v) for v in np.quantile(estimates,[.025,.975]))
        result.append(item)
    return result


def select_prior_samples(dataset,settings,tasks,maximum):
    lookup = {(s['de_type'],s['clean_id']):i for i,s in enumerate(dataset.sample_ids)}
    if len(lookup)!=len(dataset.sample_ids):
        raise ValueError('Ambiguous dataset sample identities')
    from utils.dataset_utils import TASK_NAMES
    indices,counts = [],{}
    for sample in settings['samples']:
        task = TASK_NAMES[sample['de_type']]
        if task not in tasks or (maximum and counts.get(task,0)>=maximum):
            continue
        key = (sample['de_type'],sample['clean_id'])
        if key not in lookup:
            raise ValueError('Prior audit sample is no longer in the validation split')
        indices.append(lookup[key]);counts[task] = counts.get(task,0)+1
    if set(counts)!=set(tasks):
        raise ValueError('Requested task is absent from the completed relation-source audit')
    return indices


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--source-audit',type=Path,default=ROOT/'experiment_results/relation_source_audit/afem26-v1')
    p.add_argument('--output',type=Path,default=ROOT/'experiment_results/relation_retention_audit/afem26-v1')
    p.add_argument('--tasks',nargs='+',choices=('denoise_25','derain'),default=['denoise_25','derain'])
    p.add_argument('--stages',nargs='+',choices=STAGES,default=list(STAGES))
    p.add_argument('--gains',nargs='+',type=float,default=[.5,.75])
    p.add_argument('--max-per-task',type=int,default=20)
    p.add_argument('--bootstrap',type=int,default=500)
    p.add_argument('--save-images-per-task',type=int,default=2)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    return p


@torch.inference_mode()
def run(args):
    if (args.max_per_task<0 or args.bootstrap<0 or args.save_images_per_task<0 or
        any(not math.isfinite(v) or not 0<=v<=1 for v in args.gains) or
        any(len(set(getattr(args,key)))!=len(getattr(args,key)) for key in ('tasks','stages','gains'))):
        raise ValueError('Invalid sample, task, gain, or reporting settings')
    modes = conditions(args.stages,args.gains)
    if args.dry_run:
        print(json.dumps(dict(checkpoint=str(args.ckpt),output=str(args.output),
                             no_training=True,conditions=modes),indent=2));return
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with (args.output.parent/('.'+args.output.name+'.lock')).open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Audit already has a writer; no process stopped') from error
        return _run(args,modes)


def _run(args,modes):
    if args.output.exists() and not args.resume:
        raise FileExistsError('Use --resume or a fresh output; existing results are never overwritten')
    from evaluate_experiment import clean_state_dict
    from experiments.adair_skip_matching.runtime import inspect_source,load_payload,source_digest
    from experiments.bottleneck_afem.model import AdaIR
    from experiments.multiscale_tksa.data import FiveTaskDataset
    from experiments.star_encoder.data import dataset_args
    from experiments.star_encoder.runtime import training_data_digest
    from experiments.invariant_encoder.metrics import region_errors
    from utils.dataset_utils import TASK_NAMES,validation_group_key
    if args.device=='cuda':
        from experiments.official_msfn.run import ensure_gpu_idle
        ensure_gpu_idle()
    settings_path = args.source_audit/'settings.json'
    prior = json.loads(settings_path.read_text())
    completion = json.loads((args.source_audit/'audit_complete.json').read_text())
    prior_records = json.loads((args.source_audit/'records.json').read_text())
    if completion.get('fingerprint')!=prior['fingerprint'] or prior_records.get('fingerprint')!=prior['fingerprint']:
        raise RuntimeError('Completed prior audit fingerprint mismatch')
    if (completion.get('samples')!=len(prior['samples']) or
        set(prior_records['completed'])!={sample['index'] for sample in prior['samples']}):
        raise RuntimeError('Prior audit is not complete for its declared sample inventory')
    cfg,epoch,digest = inspect_source(args.ckpt)
    if (digest!=prior['checkpoint_sha256'] or training_data_digest()!=prior['training_data_sha256'] or
        source_digest()!=prior['source_digest'] or cfg['seed']!=prior['seed']):
        raise RuntimeError('Source checkpoint, code, data or split differs from prior audit')
    if file_digest(ROOT/'experiments/relation_source_audit.py')!=prior['audit_sha256']:
        raise RuntimeError('Relation-source diagnostic code changed since the prior audit')
    torch.set_num_threads(2);torch.manual_seed(prior['seed'])
    np.random.seed(prior['seed']%(2**32));random.seed(prior['seed'])
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    dataset = FiveTaskDataset(dataset_args(dict(seed=prior['seed'],source_epoch=0),'validation',prior['patch_size']))
    indices = select_prior_samples(dataset,prior,args.tasks,args.max_per_task)
    settings = dict(version=1,checkpoint=str(args.ckpt.resolve()),checkpoint_sha256=digest,
        source_epoch=epoch,source_audit=str(args.source_audit.resolve()),
        prior_fingerprint=prior['fingerprint'],prior_records_sha256=file_digest(args.source_audit/'records.json'),
        source_digest=source_digest(),audit_sha256=file_digest(__file__),
        helper_sha256=protocol_digest([(name,file_digest(ROOT/name)) for name in (
            'experiments/relation_source_audit.py','experiments/stage_structure_audit.py',
            'experiments/frequency_interaction_audit.py','experiments/invariant_encoder/metrics.py')]),
        seed=prior['seed'],patch_size=prior['patch_size'],device=args.device,precision='FP32_no_TF32',
        conditions=modes,bootstrap=args.bootstrap,save_images_per_task=args.save_images_per_task,
        samples=[dict(index=i,**dataset.sample_ids[i]) for i in indices],no_training=True,
        formula='interaction=(metric(U+D)-metric(D))-(metric(U)-metric(native))',
        limitations=['GT-assisted QK; no clean V; not a deployable restoration method or benchmark',
            'Final RGB only: no uncalibrated intermediate RGB readouts',
            'Attenuation changes feature distributions; interactions are sensitivity, not proof of lost information',
            'Error masks are fixed GT/input proxies, not semantic labels',
            'Same selection-validation crops; exploratory multiple tests, not multiplicity-corrected',
            'All reported image means and medians include outliers; no favorable sample dropping'])
    settings['fingerprint']=protocol_digest(settings)
    path=args.output/'settings.json'
    if args.output.exists():
        if not path.is_file() or json.loads(path.read_text())!=settings:
            raise RuntimeError('Audit settings changed: choose a fresh output')
    else:
        args.output.mkdir(parents=True);atomic_json(path,settings)
    path=args.output/'records.json'
    stored=(json.loads(path.read_text()) if path.exists() else
            dict(fingerprint=settings['fingerprint'],records=[],completed=[]))
    if stored.get('fingerprint')!=settings['fingerprint']:
        raise RuntimeError('Saved progress fingerprint mismatch')
    rows,completed=stored['records'],set(stored['completed'])
    if not completed.issubset(indices) or len(completed)!=len(stored['completed']):
        raise RuntimeError('Invalid completed samples')
    for index in completed:
        if sorted(r['intervention'] for r in rows if r['sample']==index)!=sorted(m['name'] for m in modes):
            raise RuntimeError('Partial/duplicate sample in saved records')
    if any(r['sample'] not in completed for r in rows):
        raise RuntimeError('Uncommitted saved records')
    net=AdaIR(configuration='bottleneck_afem_rfem_afem').eval().requires_grad_(False)
    net.load_state_dict(clean_state_dict(load_payload(args.ckpt)),strict=True);net.to(args.device)
    prior_native={(r['task'],r['image']):r for r in prior_records['records'] if r['intervention']=='native'}
    counts,started={},time.monotonic()

    def save_reports():
        write_csv(args.output/'per_image_metrics.csv',rows)
        summary=summarize(rows,args.bootstrap)
        for item in summary:
            values=[r['delta_psnr'] for r in rows if r['task']==item['task'] and r['intervention']==item['intervention']]
            item['median_delta_psnr']=float(np.median(values))
        write_csv(args.output/'summary_metrics.csv',summary)
        effects=paired_effects(rows)
        write_csv(args.output/'paired_effects.csv',effects)
        write_csv(args.output/'interaction_summary.csv',summarize_effects(effects,args.bootstrap))

    for position,index in enumerate(indices):
        sample=dataset.sample_ids[index];task=TASK_NAMES[sample['de_type']]
        save=counts.get(task,0)<args.save_images_per_task;counts[task]=counts.get(task,0)+1
        if index in completed:continue
        _,x,y=dataset[index];x,y=x[None].to(args.device),y[None].to(args.device)
        pixels=hashlib.sha256(x.cpu().numpy().tobytes()+y.cpu().numpy().tobytes()).hexdigest()
        reference=prior_native[task,str(sample['clean_id'])]
        if pixels!=reference['pixels_sha256']:
            raise RuntimeError('Prior sample pixels/noise/crop changed')
        with capture_relations(net,['fre2']) as cache:net(y)
        native=net(x).float();baseline=metrics(x,y,native)
        if abs(baseline['psnr']-reference['psnr'])>2e-4:
            raise RuntimeError('Native prediction differs from the previous diagnostic')
        baseline.update({'region_'+key:total/count for key,(total,count) in
                         region_errors(native.clamp(0,1),y,x,sample['de_type']).items()})
        prefix=dict(carrier='AFEM_source',task=task,task_id=sample['de_type'],sample=index,
            scene=('denoise' if sample['de_type']<3 else task)+':'+validation_group_key(sample),
            image=str(sample['clean_id']),pixels_sha256=pixels)
        folder=args.output/'images'/task/str(index)
        if save:
            save_image(folder/'input.png',x);save_image(folder/'GT_DIAGNOSTIC_ONLY.png',y)
        local=[]
        for condition in modes:
            if condition['name']=='native':prediction,diagnostics=native,[]
            else:
                with intervene(net,condition,cache) as diagnostics:prediction=net(x).float()
            row=record(prefix,condition,x,y,prediction,native,baseline)
            if condition['downstream'] is None and condition['upstream']!='native':
                key='fre2__channel_'+condition['upstream']
                previous=[r for r in prior_records['records'] if r['task']==task and
                          r['image']==prefix['image'] and r['intervention']==key]
                if len(previous)!=1 or abs(row['psnr']-previous[0]['psnr'])>2e-4:
                    raise RuntimeError('Unattenuated upstream intervention no longer matches the prior audit')
            row.update(upstream=condition['upstream'],downstream=condition['downstream'],gain=condition['gain'],
                       stage_diagnostics=json.dumps(diagnostics,sort_keys=True))
            local.append(row)
            if save:save_image(folder/(condition['name']+'.png'),prediction)
        rows.extend(local);completed.add(index)
        atomic_json(path,dict(fingerprint=settings['fingerprint'],records=rows,completed=sorted(completed)))
        save_reports()
        atomic_json(args.output/'progress.json',dict(completed=len(completed),total=len(indices),
            last_task=task,elapsed_this_session_seconds=time.monotonic()-started))
        print(f'Retention audit {position+1}/{len(indices)} {task}: '+json.dumps(
            {r['intervention']:round(r['delta_psnr'],5) for r in local}),flush=True)
    save_reports()
    atomic_json(args.output/'audit_complete.json',dict(fingerprint=settings['fingerprint'],
        samples=len(completed),conditions=len(modes),no_training=True,diagnostic_only=True))
    print('Completed diagnostic ONLY: '+str(args.output/'interaction_summary.csv'),flush=True)


if __name__=='__main__':
    run(parser().parse_args())
