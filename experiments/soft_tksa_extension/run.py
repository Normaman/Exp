"""Continue soft-TKSA epochs 21--40 at unchanged constant learning rates."""
import argparse
import copy
import fcntl
import json
import math
from pathlib import Path
import shlex
import subprocess

import torch

from experiments.soft_tksa import run as parent
from experiments.soft_tksa.runtime import ROOT, source_digest, training_data_digest
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest

SOURCE = ROOT/'experiment_checkpoints/soft-tksa-v1-b2-soft-20-seed20261013/last.ckpt'
RUN = 'soft-tksa-extension-v1-b2-soft-40-seed20261013'
DIRECTORY = ROOT/'experiment_checkpoints'/RUN
OUTPUT = ROOT/'experiment_results/soft_tksa_extension/soft-tksa-v1-b2-to40'
PEAKS = dict(frequency_shared=5e-6, new_modules=5e-5, main_backbone=2e-6)


def code_digest():
    paths = [*sorted(Path(__file__).parent.glob('*.py')),ROOT/'scripts/run_soft_tksa_extend40.sh']
    return protocol_digest([(str(p.relative_to(ROOT)),file_digest(p)) for p in paths])


def validate_state(payload):
    hp = payload['hyper_parameters']; cfg = hp['joint_configuration']
    if hp['model_variant'] != 'cart_ablation_soft_tksa_soft':
        raise ValueError('Expected the native soft-band + TKSA model')
    if hp['lr_schedule'] != 'constant_peak_from_step_zero' or cfg['source_epoch'] != 17:
        raise ValueError('Unexpected schedule or sampler origin')
    if (hp['warmup_updates'],hp['lr_start_factor'],hp['lr_min_factor']) != (0,1.,1.):
        raise ValueError('Expected constant peak without warmup')
    step = (payload['epoch']+1)*384
    if payload['global_step'] != step or payload['sparse_attention_optimizer_steps'] != dict(attempted=step,successful=step):
        raise ValueError('Only completed epochs with consistent optimizer counters can resume')
    if float(payload['state_dict']['net.decoder_level1.2.attn.sparse_progress']) != 1.:
        raise ValueError('Incomplete TKSA')
    if len(payload['optimizer_states']) != 1 or len(payload['lr_schedulers']) != 1:
        raise ValueError('Expected one AdamW optimizer and one constant scheduler')
    groups=payload['optimizer_states'][0]['param_groups']
    if [g['name'] for g in groups] != list(PEAKS):
        raise ValueError('Optimizer groups changed')
    for group in groups:
        if not math.isclose(group['lr'],PEAKS[group['name']],rel_tol=1e-8,abs_tol=0.):
            raise ValueError('Learning rate differs from the constant peak')
    if payload['lr_schedulers'][0]['last_epoch'] != step:
        raise ValueError('Scheduler position differs from optimizer updates')


def extend_payload(source, source_sha, implementation_sha):
    validate_state(source)
    hp=source['hyper_parameters']; old=hp['joint_configuration']
    if source['epoch'] != 19 or hp['max_epochs'] != 20 or old['epochs'] != 20 or 'extension' in old:
        raise ValueError('Start only from the completed original epoch-20 last checkpoint')
    cfg=copy.deepcopy(old)
    cfg.update(epochs=40,report_directory=str(OUTPUT))
    cfg['extension']=dict(version=1,start_epoch=20,finish_epoch=40,
        source_path=str(SOURCE),source_sha256=source_sha,implementation_sha256=implementation_sha,
        parent_study_fingerprint=old['study_fingerprint'],parent_report_directory=old['report_directory'],
        schedule='unchanged_constant_peak',optimizer='all AdamW states preserved',
        reporting='every 5 epochs; advisory only; no automatic stopping or LR changes')
    cfg.pop('study_fingerprint')
    cfg['study_fingerprint']=protocol_digest(cfg)
    result=dict(source)
    result['hyper_parameters']=copy.deepcopy(hp)
    result['hyper_parameters'].update(max_epochs=40,joint_configuration=cfg,
        study_fingerprint=cfg['study_fingerprint'])
    # Do not let a new checkpoint callback overwrite/delete the previous run's best.
    result['callbacks']={}
    return result


def validate_provenance(payload):
    validate_state(payload)
    hp=payload['hyper_parameters'];cfg=hp['joint_configuration']
    unsigned={k:v for k,v in cfg.items() if k!='study_fingerprint'}
    if cfg['study_fingerprint'] != protocol_digest(unsigned) or hp['study_fingerprint'] != cfg['study_fingerprint']:
        raise RuntimeError('Configuration fingerprint changed')
    if cfg['source_sha256'] != source_digest() or cfg['training_data_sha256'] != training_data_digest():
        raise RuntimeError('Original implementation or training data changed')
    for path,sha in [(cfg['source_checkpoint'],cfg['source_checkpoint_sha256']),
                     (cfg['official_checkpoint'],cfg['official_sha256'])]:
        if file_digest(path)!=sha:raise RuntimeError(f'Source checkpoint changed: {path}')
    if 'extension' in cfg:
        ext=cfg['extension']
        if (ext['implementation_sha256']!=code_digest() or hp['max_epochs']!=40 or cfg['epochs']!=40
                or not 20<=payload['epoch']+1<=40 or file_digest(ext['source_path'])!=ext['source_sha256']):
            raise RuntimeError('Extension source/code/budget changed')


def prepare():
    manifest_path=OUTPUT/'extension.json';transition=DIRECTORY/'transition.ckpt'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if file_digest(transition)!=manifest['transition_sha256']:
            raise RuntimeError('Prepared transition changed')
        resume=DIRECTORY/'last.ckpt'
        if not resume.exists():resume=transition
        payload=torch.load(resume,map_location='cpu',weights_only=False,mmap=True)
        validate_provenance(payload)
        if payload['hyper_parameters']['joint_configuration']!=manifest['configuration']:
            raise RuntimeError('Wrong extension checkpoint')
    else:
        if DIRECTORY.exists() or (OUTPUT/'configuration.json').exists():
            raise RuntimeError('Partial setup exists; inspect it before retrying')
        source=torch.load(SOURCE,map_location='cpu',weights_only=False,mmap=True)
        validate_provenance(source)
        payload=extend_payload(source,file_digest(SOURCE),code_digest())
        validate_provenance(payload)
        cfg=payload['hyper_parameters']['joint_configuration']
        history=Path(cfg['extension']['parent_report_directory'])
        records=[]
        for epoch in range(1,21):
            record=json.loads((history/f'validation-{epoch:03d}.json').read_text())
            if record['epoch']!=epoch:raise RuntimeError('Invalid parent validation history')
            records.append(record)
        DIRECTORY.mkdir(parents=True,exist_ok=False)
        temporary=transition.with_suffix('.tmp')
        torch.save(payload,temporary);temporary.replace(transition)
        # Carry the fixed-validation history so epoch25 compares 16--20 vs21--25.
        for record in records:atomic_json(OUTPUT/f'validation-{record["epoch"]:03d}.json',record)
        atomic_json(OUTPUT/'configuration.json',cfg)
        atomic_json(manifest_path,dict(configuration=cfg,transition_sha256=file_digest(transition)))
        resume=transition
    cfg=payload['hyper_parameters']['joint_configuration']
    if json.loads((OUTPUT/'configuration.json').read_text())!=cfg:
        raise RuntimeError('Configuration file differs from checkpoint')
    argv=parent.command(cfg,OUTPUT/'configuration.json',RUN,resume=resume)
    argv[2]='experiments.soft_tksa_extension.train'
    return argv,payload['epoch']+1>=40


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.dry_run:
        source=torch.load(SOURCE,map_location='cpu',weights_only=False,mmap=True)
        validate_provenance(source)
        payload=extend_payload(source,file_digest(SOURCE),code_digest())
        validate_provenance(payload)
        print('Validated epoch20 -> epoch40; 20 additional epochs; unchanged AdamW/scheduler/data epoch.')
        print('LR:',PEAKS,'; reports at epochs25/30/35/40; no automatic stopping or LR changes.')
        print('Dry run only: no files written, no training started.')
        return
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        argv,complete=prepare()
        print(shlex.join(argv),flush=True)
        if args.prepare_only or complete:
            print('Prepared or already complete; no training started.');return
        parent.ensure_gpu_idle()
        subprocess.run(argv,cwd=ROOT,check=True)


if __name__=='__main__':
    main()
