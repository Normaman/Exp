"""Prepare an execution-only continuation, preserving model/Adam/scheduler/loops."""
import argparse
import copy
import fcntl
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess

import torch
from experiments.reference_recovery.run import train_command
from experiments.reference_recovery.runtime import source_digest as original_digest,training_data_digest
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .runtime import ROOT,execution_digest,implementation_digest

SOURCE=ROOT/'experiment_checkpoints/reference-recovery-v2-contribution-40-seed20261013/last.ckpt'
RUN='reference-recovery-v2-contribution-fast-v1-40-seed20261013'
DIRECTORY=ROOT/'experiment_checkpoints'/RUN
OUTPUT=ROOT/'experiment_results/reference_recovery_fast/reference-recovery-v2-contribution-fast-v1'
BENCHMARK=ROOT/'experiment_results/reference_recovery_fast/preflight/benchmark.json'
PEAKS=dict(frequency_shared=5e-6,new_modules=5e-5,main_backbone=2e-6)


def validate_state(payload):
    hp=payload['hyper_parameters'];cfg=hp['study_configuration']
    if hp['model_variant']!='cart_ablation_reference_recovery_contribution' or cfg['arm']!='contribution':
        raise ValueError('Expected reference-recovery contribution checkpoint')
    if cfg['precision']!='bf16-mixed' or cfg['epochs']!=40 or hp['max_epochs']!=40:
        raise ValueError('This continuation pins BF16 and the original 40-epoch budget')
    completed=payload['epoch']+1;step=completed*384
    if payload['global_step']!=step or payload['context_spatial_optimizer_steps']!=dict(attempted=step,successful=step):
        raise ValueError('Only completed epochs with consistent optimizer counters may resume')
    if not 1<=completed<=40 or len(payload['optimizer_states'])!=1 or len(payload['lr_schedulers'])!=1:
        raise ValueError('Unexpected training state')
    groups=payload['optimizer_states'][0]['param_groups']
    if [g['name'] for g in groups]!=list(PEAKS):raise ValueError('Optimizer parameter group order changed')
    for g in groups:
        if not math.isclose(g['lr'],PEAKS[g['name']],rel_tol=1e-8):raise ValueError('Learning rates changed')
    if payload['lr_schedulers'][0]['last_epoch']!=step:raise ValueError('Scheduler position changed')
    if float(payload['state_dict']['net.decoder_level1.2.attn.mix_progress'])!=1.:
        raise ValueError('Reference migration is incomplete')
    unsigned={k:v for k,v in cfg.items() if k!='study_fingerprint'}
    if cfg['study_fingerprint']!=protocol_digest(unsigned) or hp['study_fingerprint']!=cfg['study_fingerprint']:
        raise ValueError('Configuration fingerprint changed')


def validate_provenance(payload):
    validate_state(payload);cfg=payload['hyper_parameters']['study_configuration']
    if cfg['source_sha256']!=original_digest() or cfg['training_data_sha256']!=training_data_digest():
        raise RuntimeError('Original implementation or training data changed')
    if file_digest(cfg['official'])!=cfg['official_sha256']:raise RuntimeError('Official checkpoint changed')
    if 'fast_continuation' in cfg:
        fast=cfg['fast_continuation']
        if fast['implementation_sha256']!=implementation_digest() or fast['execution_sha256']!=execution_digest():
            raise RuntimeError('Fast implementation changed')
        if payload.get('fast_reference_execution')!=fast:raise RuntimeError('Fast checkpoint marker changed')
        if file_digest(fast['source_path'])!=fast['source_sha256']:raise RuntimeError('Original resume source changed')


def transition_payload(source,source_sha,proof):
    validate_state(source)
    hp=source['hyper_parameters'];old=hp['study_configuration']
    if 'fast_continuation' in old or source['epoch']+1>=40:raise ValueError('Expected incomplete original execution')
    if (not proof.get('passed') or proof.get('source_sha256')!=source_sha
            or proof.get('execution_sha256')!=execution_digest()):
        raise RuntimeError('A passing equivalence/speed benchmark for this checkpoint and implementation is required')
    cfg=copy.deepcopy(old)
    cfg.update(run_name=RUN,report_directory=str(OUTPUT))
    cfg['fast_continuation']=dict(version=1,source_path=str(SOURCE),source_sha256=source_sha,
        source_epoch=source['epoch']+1,parent_report_directory=old['report_directory'],
        parent_study_fingerprint=old['study_fingerprint'],implementation_sha256=implementation_digest(),
        execution_sha256=execution_digest(),accumulate_grad_batches=4,
        execution='main backward reuse; scaled BF16 auxiliary replay; cached geometry; score graph retained',
        budget='unchanged; finish at epoch40',schedule='unchanged constant peaks')
    cfg.pop('study_fingerprint');cfg['study_fingerprint']=protocol_digest(cfg)
    result=dict(source);result['hyper_parameters']=copy.deepcopy(hp)
    result['hyper_parameters'].update(study_configuration=cfg,study_fingerprint=cfg['study_fingerprint'])
    result['fast_reference_execution']=cfg['fast_continuation']
    # Keep the existing global best, rebasing only callback paths. The rolling
    # save callback starts fresh so it cannot delete the original last.ckpt.
    callbacks={}
    for key,state in source.get('callbacks',{}).items():
        if state.get('monitor')!='val_score':continue
        state=copy.deepcopy(state);state['dirpath']=str(DIRECTORY)
        for name in ('best_model_path','kth_best_model_path','last_model_path'):
            if state.get(name):state[name]=str(DIRECTORY/Path(state[name]).name)
        state['best_k_models']={str(DIRECTORY/Path(path).name):score for path,score in state['best_k_models'].items()}
        callbacks[key]=state
    if len(callbacks)!=1:raise RuntimeError('Expected exactly one prior balanced-best callback')
    result['callbacks']=callbacks
    return result


def equal_tree(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b


def prepare():
    manifest=OUTPUT/'continuation.json';transition=DIRECTORY/'transition.ckpt'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if file_digest(transition)!=saved['transition_sha256']:raise RuntimeError('Prepared transition changed')
        resume=DIRECTORY/'last.ckpt'
        if not resume.exists():resume=transition
        payload=torch.load(resume,map_location='cpu',weights_only=False,mmap=True)
        validate_provenance(payload)
        if payload['hyper_parameters']['study_configuration']!=saved['configuration']:
            raise RuntimeError('Continuation configuration changed')
    else:
        if DIRECTORY.exists() or (OUTPUT/'configuration.json').exists():raise RuntimeError('Partial setup exists; inspect before retrying')
        source=torch.load(SOURCE,map_location='cpu',weights_only=False,mmap=True);validate_provenance(source)
        proof=json.loads(BENCHMARK.read_text());sha=file_digest(SOURCE)
        payload=transition_payload(source,sha,proof);cfg=payload['hyper_parameters']['study_configuration']
        best_states=[s for s in source['callbacks'].values() if s.get('monitor')=='val_score']
        best=Path(best_states[0]['best_model_path'])
        if not best.is_file():raise RuntimeError('Previous best checkpoint is missing')
        records=[];old=Path(cfg['fast_continuation']['parent_report_directory'])
        for epoch in range(1,source['epoch']+2):
            record=json.loads((old/f'validation-{epoch:03d}.json').read_text())
            if record['epoch']!=epoch:raise RuntimeError('Invalid prior validation history')
            records.append(record)
        DIRECTORY.mkdir(parents=True,exist_ok=False)
        temporary=transition.with_suffix('.tmp');torch.save(payload,temporary);temporary.replace(transition)
        restored=torch.load(transition,map_location='cpu',weights_only=False,mmap=True)
        fields=('state_dict','optimizer_states','lr_schedulers','loops','epoch','global_step','context_spatial_optimizer_steps')
        checks={field:equal_tree(source[field],restored[field]) for field in fields}
        if not all(checks.values()):raise RuntimeError(f'Transition state differs: {checks}')
        if file_digest(SOURCE)!=sha:raise RuntimeError('Original source changed during preparation')
        shutil.copy2(best,DIRECTORY/best.name)
        for record in records:atomic_json(OUTPUT/f'validation-{record["epoch"]:03d}.json',record)
        for f in old.glob('reference-interventions-*.json'):
            if int(f.stem.rsplit('-',1)[1])<=source['epoch']+1:shutil.copy2(f,OUTPUT/f.name)
        if (old/'initial_validation.json').exists():shutil.copy2(old/'initial_validation.json',OUTPUT/'initial_validation.json')
        atomic_json(OUTPUT/'configuration.json',cfg);atomic_json(OUTPUT/'verification.json',proof)
        atomic_json(manifest,dict(configuration=cfg,transition_sha256=file_digest(transition),
            preserved_fields=checks,prior_best=str(best),prior_best_sha256=file_digest(best),
            copied_best_sha256=file_digest(DIRECTORY/best.name)))
        resume=transition
    cfg=payload['hyper_parameters']['study_configuration']
    command=train_command(cfg,OUTPUT/'configuration.json',resume)
    command[3]='experiments.reference_recovery_fast.train'
    return command,payload['epoch']+1>=40


def refresh_prepared_runtime():
    """Refresh startup/callback metadata only, before any fast epoch was saved."""
    manifest=OUTPUT/'continuation.json';transition=DIRECTORY/'transition.ckpt'
    if not manifest.exists() or (DIRECTORY/'last.ckpt').exists():
        raise RuntimeError('Runtime refresh is limited to an unused prepared transition')
    saved=json.loads(manifest.read_text())
    if file_digest(transition)!=saved['transition_sha256']:raise RuntimeError('Prepared transition changed')
    before=torch.load(transition,map_location='cpu',weights_only=False,mmap=True)
    validate_state(before)
    previous=before['hyper_parameters']['study_configuration']['fast_continuation']
    if previous['execution_sha256']!=execution_digest():
        raise RuntimeError('Gradient implementation changed; a new measured migration is required')
    source=torch.load(SOURCE,map_location='cpu',weights_only=False,mmap=True);validate_provenance(source)
    if file_digest(SOURCE)!=previous['source_sha256']:raise RuntimeError('Original source changed')
    proof=json.loads((OUTPUT/'verification.json').read_text())
    payload=transition_payload(source,file_digest(SOURCE),proof)
    fields=('state_dict','optimizer_states','lr_schedulers','loops','epoch','global_step','context_spatial_optimizer_steps')
    checks={field:equal_tree(before[field],payload[field]) for field in fields}
    if not all(checks.values()):raise RuntimeError('Runtime refresh would change numerical training state')
    backup=OUTPUT/'continuation.before-callback-fix.json'
    if not backup.exists():atomic_json(backup,saved)
    temporary=transition.with_suffix('.repair.tmp');torch.save(payload,temporary);temporary.replace(transition)
    restored=torch.load(transition,map_location='cpu',weights_only=False,mmap=True)
    if not all(equal_tree(source[field],restored[field]) for field in fields):
        raise RuntimeError('Rewritten transition differs from original numerical state')
    cfg=payload['hyper_parameters']['study_configuration']
    atomic_json(OUTPUT/'configuration.json',cfg)
    atomic_json(manifest,{**saved,'configuration':cfg,'transition_sha256':file_digest(transition),
        'runtime_repair':dict(reason='Use balanced-best resume callback instead of legacy macro filename scan',
            previous_implementation_sha256=previous['implementation_sha256'],
            numerical_state_unchanged=checks)})
    print('Prepared runtime metadata refreshed; model/Adam/scheduler/loops/counters unchanged.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run',action='store_true');p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--refresh-runtime',action='store_true')
    args=p.parse_args()
    if args.dry_run:
        source=torch.load(SOURCE,map_location='cpu',weights_only=False,mmap=True);validate_provenance(source)
        transition_payload(source,file_digest(SOURCE),json.loads(BENCHMARK.read_text()))
        print(f'Validated fast continuation: completed epoch {source["epoch"]+1} -> epoch40; Adam/scheduler/data epoch unchanged.')
        print('Dry run only; no files or training created.');return
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.refresh_runtime:refresh_prepared_runtime()
        command,complete=prepare();print(shlex.join(command),flush=True)
        if args.prepare_only or complete:print('Prepared or complete; no training started.');return
        ensure_gpu_idle();subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
