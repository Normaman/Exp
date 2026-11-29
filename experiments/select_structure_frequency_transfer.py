"""Export ONLY the independently passing frequency arm from shared fitting.

Never change signed study sources or failed A/AB reports. Unchanged native
training still checks a new preparation directory and the full-image gate.
Default exports only; --train foreground or --background explicitly launches.
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import torch
from evaluate_experiment import clean_state_dict
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.star_encoder.prepare import atomic_torch
from experiments.structure_frequency_chain import runtime
from experiments.structure_frequency_chain.model import AdaIR, PREFIX
from experiments.multiscale_tksa.data import TASKS
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest


def configuration(previous,tag):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',tag):raise ValueError('Simple NEW tag required')
    cfg=dict(previous)
    cfg.update(arm='frequency',model_variant='cart_ablation_'+PREFIX+'frequency',
        run_name=f'{tag}-frequency-{previous["epochs"]}-seed{previous["seed"]}',
        report_directory=str(runtime.ROOT/'experiment_results/structure_frequency_chain'/tag/'frequency'),
        preparation_directory=str(runtime.ROOT/'experiment_results/structure_frequency_chain'/tag/'preparation'))
    cfg.pop('study_fingerprint',None);cfg['study_fingerprint']=protocol_digest(cfg)
    if Path(cfg['preparation_directory']).resolve()==Path(previous['preparation_directory']).resolve():
        raise ValueError('Do not overwrite the shared preparation')
    return cfg


def select(previous,saved,report,which,last_metrics=None):
    fingerprint=runtime.preparation_fingerprint(previous)
    if saved.get('preparation_fingerprint')!=fingerprint or report.get('preparation_fingerprint')!=fingerprint:
        raise RuntimeError('Shared fitting provenance changed')
    if (saved.get('step')!=report.get('updates_executed') or
        saved.get('selected_step')!=report.get('selected_step')):
        raise RuntimeError('Shared last/best fitting steps disagree')
    if which=='last':
        step=saved['step'];state=saved['state_dict']
        if last_metrics is None or last_metrics.get('step')!=step:raise RuntimeError('Missing matching last-step validation')
        metrics=last_metrics['arms']['frequency']
    else:
        step=saved['selected_step'];state=saved['best_state'];metrics=saved['best']['frequency']
    if not 0<=step<=previous['prepare_max_steps']:raise RuntimeError('Invalid fitting step')
    delta=metrics.get('task_delta_psnr',{})
    if (set(delta)!=set(TASKS) or not metrics.get('passed') or
        any(not torch.isfinite(torch.tensor(v)) or v < -previous['init_tolerance'] for v in delta.values())):
        raise RuntimeError('Frequency arm has not passed its OWN unchanged initialization threshold')
    if int(state.get('_structure_frequency_arm',-1))!=2 or int(state.get('_structure_frequency_version',-1))!=1:
        raise RuntimeError('Expected native shared JOINT fitting snapshot')
    return step,state,metrics


def export(previous,cfg,saved,step,state,metrics,provenance):
    root,weights,report,_=runtime.prepared_paths(cfg)
    sidecar=root.parent/'single-arm-export.json'
    if sidecar.exists():
        if json.loads(sidecar.read_text())!=provenance:raise RuntimeError('Export provenance changed; use another tag')
        if not runtime.check_prepared(cfg):raise RuntimeError('Export is incomplete or was modified')
        recorded=json.loads((Path(cfg['report_directory'])/'configuration.json').read_text())
        if recorded!=cfg:raise RuntimeError('Exported training recipe changed')
        return
    if root.parent.exists():raise RuntimeError('Destination already exists without export provenance; use another tag')
    source=clean_state_dict(runtime.load_payload(previous['source_checkpoint']))
    net=AdaIR(configuration=PREFIX+'frequency',source_state=source)
    net.load_joint_replacements(state)
    for key,value in source.items():
        if not net.is_replacement_parameter(key) and not torch.equal(net.state_dict()[key],value):
            raise RuntimeError('Unselected encoder/backbone tensor changed: '+key)
    runtime.save_configuration(Path(cfg['report_directory'])/'configuration.json',cfg)
    atomic_torch(weights,dict(state_dict={'net.'+k:v for k,v in runtime.cpu_state(net).items()},
        preparation=dict(fingerprint=runtime.preparation_fingerprint(cfg),arm='frequency',step=step,single_arm=True)))
    atomic_json(report,dict(preparation_fingerprint=runtime.preparation_fingerprint(cfg),passed=True,
        passed_arms=['frequency'],unselected_arms_approved=False,after_fit={'frequency':metrics},
        updates_executed=saved['step'],selected_step=step,prepared_sha256={'frequency':file_digest(weights)},
        note='ONLY frequency is approved. Original shared A/AB failure is preserved. Native full-image gate still required.'))
    atomic_json(sidecar,provenance)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-config',type=Path,default=runtime.ROOT/'experiment_results/structure_frequency_chain/structure-frequency-chain-fit4096-v1/frequency/configuration.json')
    p.add_argument('--tag',default='structure-frequency-b-fit4096-v1')
    p.add_argument('--snapshot',choices=('last','best'),default='last')
    p.add_argument('--dry-run',action='store_true')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--train',action='store_true')
    mode.add_argument('--background',action='store_true')
    args=p.parse_args()
    previous=json.loads(args.from_config.read_text());runtime.check(previous)
    old_root,_,old_report,old_last=runtime.prepared_paths(previous)
    saved=runtime.load_payload(old_last);report=json.loads(old_report.read_text())
    metric_path=old_root/f'fit-{saved["step"]:04d}.json'
    last_metrics=json.loads(metric_path.read_text()) if args.snapshot=='last' else None
    step,state,metrics=select(previous,saved,report,args.snapshot,last_metrics)
    cfg=configuration(previous,args.tag);runtime.check(cfg)
    config_path=Path(cfg['report_directory'])/'configuration.json'
    provenance=dict(version=1,arm='frequency',which=args.snapshot,selected_step=step,
        previous_configuration_sha256=file_digest(args.from_config),previous_last_sha256=file_digest(old_last),
        previous_report_sha256=file_digest(old_report),export_script_sha256=file_digest(Path(__file__)),
        last_metrics_sha256=file_digest(metric_path) if last_metrics else None,
        unchanged_initialization_tolerance=cfg['init_tolerance'])
    command=[sys.executable,'-u','-m','experiments.structure_frequency_chain.train','--study-config',str(config_path)]
    print('Export ONLY B from fitting step '+str(step)+': '+json.dumps(metrics['task_delta_psnr']),flush=True)
    print(shlex.join(command),flush=True)
    if args.dry_run:return
    ensure_gpu_idle()
    export(previous,cfg,saved,step,state,metrics,provenance)
    # Optional cached references: native full_validation rechecks the entire
    # recipe/inventory fingerprint before using any of these rows.
    cache=runtime.ROOT/'experiment_results/adair_skip_matching/adair-afem-skip-v1/full-validation-reference.json'
    target=Path(cfg['report_directory']).parent/'full-validation-reference.json'
    if cache.exists() and not target.exists():
        payload=json.loads(cache.read_text());recipe=payload.get('recipe',{})
        if (recipe.get('source')==cfg['source_checkpoint_sha256'] and recipe.get('official')==cfg['official_sha256'] and
            recipe.get('data')==cfg['training_data_sha256'] and payload.get('fingerprint')==protocol_digest(recipe)):
            atomic_json(target,payload)
    if args.background:
        folder=Path(cfg['report_directory']);log=folder/'training.log'
        with log.open('a') as handle:
            process=subprocess.Popen(command,cwd=runtime.ROOT,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(folder/'launch.json',dict(pid=process.pid,command=command,log=str(log),epochs=cfg['epochs']))
        print(f'Launched PID {process.pid}; log {log}',flush=True)
    elif args.train:subprocess.run(command,cwd=runtime.ROOT,check=True)


if __name__=='__main__':main()
