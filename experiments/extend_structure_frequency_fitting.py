"""Extend an existing bounded fitting run, NEVER restart or silently edit it.

External to the signed study package: preserve old code/configuration hashes.
Copy native last weights, Adam moments, successful step and selected-best
snapshot to a NEW tag; change only the fitting cap and destination names.
Default action is fitting ONLY, not reconstruction training.
"""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import re
import shlex
import sys
from experiments.official_msfn.run import ensure_gpu_idle
from experiments.star_encoder.prepare import atomic_torch
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from experiments.structure_frequency_chain import runtime
from experiments.structure_frequency_chain.model import ARMS, PREFIX


def configurations(previous, tag, max_steps):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', tag) or max_steps <= previous['prepare_max_steps']:
        raise ValueError('Use a simple NEW tag and a larger TOTAL fitting limit')
    result=[]
    for arm in ARMS:
        cfg=copy.deepcopy(previous)
        cfg.update(arm=arm, model_variant='cart_ablation_'+PREFIX+arm,
            prepare_max_steps=max_steps,
            run_name=f'{tag}-{arm}-{previous["epochs"]}-seed{previous["seed"]}',
            report_directory=str(runtime.ROOT/'experiment_results/structure_frequency_chain'/tag/arm),
            preparation_directory=str(runtime.ROOT/'experiment_results/structure_frequency_chain'/tag/'preparation'))
        cfg.pop('study_fingerprint',None)
        cfg['study_fingerprint']=protocol_digest(cfg)
        if Path(cfg['preparation_directory']).resolve()==Path(previous['preparation_directory']).resolve():
            raise ValueError('Continuation must not overwrite the original preparation')
        result.append(cfg)
    return result


def validate_snapshot(previous, saved, report):
    fingerprint=runtime.preparation_fingerprint(previous)
    step=saved.get('step',-1)
    if (saved.get('preparation_fingerprint')!=fingerprint or report.get('preparation_fingerprint')!=fingerprint or
        not 0<step<=previous['prepare_max_steps'] or report.get('updates_executed')!=step or
        not 0<=saved.get('selected_step',-1)<=step or report.get('selected_step')!=saved.get('selected_step')):
        raise RuntimeError('Old report/last/best provenance or fitting step mismatch')
    if report.get('passed'):
        raise RuntimeError('Preparation already passed; no extension needed. Run reconstruction training instead')
    for key in ('state_dict','best_state'):
        state=saved.get(key,{})
        if (int(state.get('_structure_frequency_version',-1))!=1 or
            int(state.get('_structure_frequency_arm',-1))!=ARMS.index('joint')):
            raise RuntimeError('Expected shared native JOINT fitting weights and best snapshot')
    optimizer=saved.get('optimizer',{})
    if len(optimizer.get('param_groups',[]))!=1 or not optimizer.get('state'):
        raise RuntimeError('Missing native fitting Adam state')
    if optimizer['param_groups'][0]['lr']!=previous['prepare_lr']:
        raise RuntimeError('Fitting LR differs from recorded recipe; refuse implicit LR changes')
    if set(saved.get('best',{}))!=set(ARMS):raise RuntimeError('Incomplete shared A/B/AB best metrics')
    return step


def continuation_command(cfg, tag):
    # These explicit flags also reproduce non-default original study settings.
    command=['bash','scripts/run_structure_frequency_chain.sh','--tag',tag,'--source',cfg['source_checkpoint'],
        '--epochs',str(cfg['epochs']),'--prepare-max-steps',str(cfg['prepare_max_steps']),
        '--prepare-lr',str(cfg['prepare_lr']),'--init-tolerance',str(cfg['init_tolerance']),
        '--lr',str(cfg['lr']),'--backbone-lr',str(cfg['backbone_lr']),
        '--new-module-lr',str(cfg['new_module_lr']),'--replacement-lr',str(cfg['replacement_lr']),
        '--precision',cfg['precision'],'--num-workers',str(cfg['num_workers'])]
    return command


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-config',type=Path,default=runtime.ROOT/'experiment_results/structure_frequency_chain/structure-frequency-chain-v1/encoder/configuration.json')
    p.add_argument('--tag',default='structure-frequency-chain-fit4096-v1')
    p.add_argument('--max-steps',type=int,default=4096,help='TOTAL cap, not additional steps')
    p.add_argument('--dry-run',action='store_true',help='Read-only provenance/configuration inspection')
    p.add_argument('--setup-only',action='store_true',help='Copy continuation snapshot/configs without running fitting')
    args=p.parse_args()
    previous=json.loads(args.from_config.read_text());runtime.check(previous)
    old_root,_,old_report_path,old_last=runtime.prepared_paths(previous)
    report=json.loads(old_report_path.read_text())
    saved=runtime.load_payload(old_last)
    step=validate_snapshot(previous,saved,report)
    jobs=configurations(previous,args.tag,args.max_steps)
    if args.max_steps<=step:raise ValueError('Total cap must exceed the saved step')
    for cfg in jobs:runtime.check(cfg)
    new_root,_,_,new_last=runtime.prepared_paths(jobs[0])
    study_root=new_root.parent
    sidecar=study_root/'fitting-extension.json'
    provenance=dict(version=1,previous_configuration_sha256=file_digest(args.from_config),
        previous_last_sha256=file_digest(old_last),previous_report_sha256=file_digest(old_report_path),
        previous_preparation_fingerprint=runtime.preparation_fingerprint(previous),
        preparation_fingerprint=runtime.preparation_fingerprint(jobs[0]),
        resumed_at_step=step,total_max_steps=args.max_steps,additional_max_steps=args.max_steps-step,
        optimizer='Exact last Adam moments and LR retained; only the cap/destination changed',
        shared_source_sha256=previous['source_sha256'],extension_script_sha256=file_digest(Path(__file__)),
        formal_training_started=False)
    print(json.dumps(provenance,ensure_ascii=False,indent=2),flush=True)
    print('After fitting PASSES, reconstruction training command:\n'+shlex.join(continuation_command(jobs[0],args.tag)),flush=True)
    if args.dry_run:return
    ensure_gpu_idle()
    # A read-only fd can lock the old preparation without modifying its files.
    with (old_root/'preparation.lock').open('r') as old_lock:
        try:fcntl.flock(old_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError('Original fitting is still running; no process was stopped') from error
        if file_digest(old_last)!=provenance['previous_last_sha256'] or file_digest(old_report_path)!=provenance['previous_report_sha256']:
            raise RuntimeError('Original fitting changed during inspection')
        if sidecar.exists():
            if json.loads(sidecar.read_text())!=provenance:
                raise RuntimeError('Continuation provenance changed; choose another tag')
            if not new_last.exists():raise RuntimeError('Continuation snapshot is missing; do not silently restart')
            native=runtime.load_payload(new_last)
            if (native.get('preparation_fingerprint')!=runtime.preparation_fingerprint(jobs[0]) or
                not step<=native.get('step',-1)<=args.max_steps):
                raise RuntimeError('Continuation snapshot step/recipe changed')
        else:
            if study_root.exists():raise RuntimeError('Destination already exists without extension provenance; use a new tag')
            for cfg in jobs:runtime.save_configuration(Path(cfg['report_directory'])/'configuration.json',cfg)
            # All tensors/moments/step/best values are unchanged; only the
            # explicitly authorized larger-budget recipe fingerprint differs.
            saved['preparation_fingerprint']=runtime.preparation_fingerprint(jobs[0])
            atomic_torch(new_last,saved)
            atomic_json(sidecar,provenance)
    del saved
    if args.setup_only:return
    from experiments.structure_frequency_chain.prepare import run
    run(jobs[0])
    print('Fitting passed; reconstruction training was NOT started.',flush=True)


if __name__=='__main__':main()
