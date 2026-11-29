import json
import math
from pathlib import Path
import torch
from experiments.stage_adaptir.runtime import (ROOT,source_digest as parent_digest,
    validate_configuration as validate_fit_configuration,migration_fingerprint,data_args,load_payload)
from experiments.stage_adaptir.model import ARMS
from experiments.star_encoder.runtime import training_data_digest
from utils.evaluation_progress import file_digest,protocol_digest,atomic_json
from .model import PREFIX,VERSION

DEFAULT_FIT=ROOT/'experiment_results/stage_adaptir/stage-adaptir-v1/migration/fit-last.pt'
DEFAULT_FIT_CONFIG=ROOT/'experiment_results/stage_adaptir/stage-adaptir-v1/spectral/configuration.json'
VARIANTS={a:'cart_ablation_'+PREFIX+a for a in ARMS}


def source_digest():
    files=[*sorted(Path(__file__).parent.glob('*.py')),
           ROOT/'scripts/run_stage_adaptir_joint.sh',ROOT/'scripts/evaluate_stage_adaptir_joint.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[
        (str(p.relative_to(ROOT)),file_digest(p)) for p in files]))


def register():
    from utils.model_factory import MODEL_MODULES
    for name in VARIANTS.values():
        module='experiments.stage_adaptir_joint.model'
        if MODEL_MODULES.get(name) not in (None,module):raise RuntimeError('Registry collision')
        MODEL_MODULES[name]=module


def inspect_fit(path,config_path):
    """Select embedded BEST state, never the rolling last state or its AdamW."""
    path,config_path=Path(path).resolve(),Path(config_path).resolve()
    old=json.loads(config_path.read_text());validate_fit_configuration(old)
    saved=load_payload(path)
    fingerprint=migration_fingerprint(old)
    if saved.get('migration_fingerprint')!=fingerprint:
        raise RuntimeError('Fitting checkpoint and original recipe do not match')
    if not isinstance(saved.get('best_state'),dict) or not saved.get('best'):
        raise RuntimeError('Expected fit-last.pt with best_state; NOT a formal training resume')
    state=saved['best_state']
    if int(state.get('_stage_adaptir_arm',-1))!=ARMS.index('dynamic'):
        raise RuntimeError('Expected the common dynamic fitting state')
    if any(value.abs().max()>0 for name,value in state.items() if '.gain_generator.' in name):
        raise RuntimeError('Shared fit gains must still be neutral')
    root=path.parent;report_path=root/'report.json'
    report=json.loads(report_path.read_text())
    if (report.get('migration_fingerprint')!=fingerprint or
        report.get('fitting_updates_executed')!=saved.get('step') or
        report.get('after_fit')!=saved['best']):
        raise RuntimeError('Final fit report and embedded best result disagree')
    best=saved['best']
    matches=[]
    for record in sorted(root.glob('fit-*.json')):
        value=json.loads(record.read_text())
        if (value.get('task_delta_psnr')==best.get('task_delta_psnr') and
            value.get('worst_task_delta')==best.get('worst_task_delta') and
            value.get('records')==best.get('records')):
            matches.append((int(value['step']),record))
    if not matches:raise RuntimeError('Cannot identify the embedded best fitting step')
    step,record=min(matches)
    if step>int(saved['step']):raise RuntimeError('Best fitting step is beyond last update')
    meta=dict(fit_checkpoint=str(path),fit_checkpoint_sha256=file_digest(path),
        fit_configuration=str(config_path),fit_configuration_sha256=file_digest(config_path),
        fit_report=str(report_path),fit_report_sha256=file_digest(report_path),
        fit_selected_record=str(record),fit_selected_record_sha256=file_digest(record),
        fit_selected_step=step,fit_last_step=int(saved['step']),
        fit_task_delta_vs_source=best['task_delta_psnr'],fit_gate_passed=bool(report['passed']),
        fit_migration_fingerprint=fingerprint)
    return old,meta,state


def configuration(args,arm,inspection=None):
    old,meta,_=(inspection if inspection is not None else inspect_fit(args.fit_checkpoint,args.fit_configuration))
    cfg=dict(version=VERSION,arm=arm,model_variant=VARIANTS[arm],seed=old['seed'],
        source_checkpoint=old['source_checkpoint'],source_checkpoint_sha256=old['source_checkpoint_sha256'],
        source_epoch=old['source_epoch'],source_sha256=source_digest(),
        training_data_sha256=old['training_data_sha256'],official_checkpoint=old['official_checkpoint'],
        official_sha256=old['official_sha256'],epochs=args.epochs,
        lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        warmup_updates=args.warmup_epochs*384,warmup_start_factor=.1,
        precision=args.precision,num_workers=args.num_workers,samples_per_epoch=3072,
        batch_size=2,accumulate_grad_batches=4,patch_size=192,full_validation_every=5,audit_per_task=2,
        gradient_clip=1.,kernel_size=7,frequency_groups=2,row_chunk=16,rfem_depth_per_decoder_stage=1,
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed{old["seed"]}',
        report_directory=str(ROOT/'experiment_results/stage_adaptir_joint'/args.tag/arm),
        loss='final RGB L1, same for five tasks; no teacher/image-feature fitting losses',
        initialization='embedded best_state of existing fit-last.pt, NOT last state, NOT formal resume',
        failed_fit_gate_explicitly_accepted=True,no_teacher_fitting=True,
        adaptation=old['adaptation'],sampling=old['sampling'],
        lr_schedule='linear update-based warmup then constant peaks; no automatic decay/early stop',
        optimizer='NEW AdamW; existing pretrained adapters use backbone/frequency LR, only replacement operators use new-module LR',
        selection='five-family equal mean FP32 training-side full-image PSNR; not test',
        no_baseline_training=True,**meta)
    cfg['study_fingerprint']=protocol_digest(cfg)
    return cfg


def validate_configuration(cfg):
    if (cfg.get('version')!=VERSION or cfg.get('arm') not in ARMS or
        cfg.get('study_fingerprint')!=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})):
        raise RuntimeError('Changed supervised joint recipe/version')
    if cfg.get('failed_fit_gate_explicitly_accepted') is not True or cfg.get('no_teacher_fitting') is not True:
        raise RuntimeError('This study requires explicit acceptance of failed fit initialization')
    if cfg['source_sha256']!=source_digest():raise RuntimeError('Joint study source changed; use a new tag')
    if cfg['training_data_sha256']!=training_data_digest():raise RuntimeError('Training data changed')
    for key,digest in [('source_checkpoint','source_checkpoint_sha256'),('official_checkpoint','official_sha256'),
            ('fit_checkpoint','fit_checkpoint_sha256'),('fit_configuration','fit_configuration_sha256'),
            ('fit_report','fit_report_sha256'),('fit_selected_record','fit_selected_record_sha256')]:
        if file_digest(cfg[key])!=cfg[digest]:raise RuntimeError('Reference artifact changed: '+key)


def initial_state(cfg):
    saved=load_payload(cfg['fit_checkpoint'])
    if (saved.get('migration_fingerprint')!=cfg['fit_migration_fingerprint'] or
        saved.get('step')!=cfg['fit_last_step'] or
        saved.get('best',{}).get('task_delta_psnr')!=cfg['fit_task_delta_vs_source']):
        raise RuntimeError('Selected best fitting state changed')
    return saved['best_state']


def load_initialization(net,cfg,write_report=True):
    state=initial_state(cfg)
    net.load_migration(state)
    # Every tensor must be the selected state; only the spectral/dynamic arm
    # marker changes. Do not silently choose the embedded last state instead.
    expected=dict(state);expected['_stage_adaptir_arm']=net._stage_adaptir_arm.detach().cpu()
    actual=net.state_dict()
    if actual.keys()!=expected.keys():raise RuntimeError('Incomplete best fitting state')
    for key,value in expected.items():
        if not torch.equal(actual[key].detach().cpu(),value.detach().cpu()):
            raise RuntimeError('Initial tensor differs from selected fit best: '+key)
    for p in net.parameters():p.requires_grad_(True)
    if write_report:
        atomic_json(Path(cfg['report_directory'])/'initialization.json',dict(
            study_fingerprint=cfg['study_fingerprint'],fit_selected_step=cfg['fit_selected_step'],
            fit_last_step=cfg['fit_last_step'],fit_gate_passed=cfg['fit_gate_passed'],
            accepted_failed_fit=True,fit_task_delta_vs_source=cfg['fit_task_delta_vs_source'],
            exact_selected_state_loaded=True,all_active_parameters_unfrozen=True,
            teacher_fitting_executed=False,optimizer_state_loaded=False,
            note='Selection only, not a new successful migration audit. Starting performance may remain well below source.'))


def warmup_factor(updates,cfg):
    total=cfg['warmup_updates'];start=cfg['warmup_start_factor']
    if updates<0 or total<0 or not 0<start<=1:raise ValueError('Invalid warmup')
    return 1. if total==0 or updates>=total else start+(1-start)*updates/total


def peak_rates(cfg):
    return dict(main_backbone=cfg['backbone_lr'],frequency_shared=cfg['lr'],new_modules=cfg['new_module_lr'])


def native_checkpoint(path,cfg):
    saved=load_payload(path)
    hp=saved.get('hyper_parameters',{})
    if hp.get('stage_adaptir_joint_version')!=VERSION or hp.get('study_configuration')!=cfg:
        raise RuntimeError('Expected native joint-training checkpoint, NOT fit-last.pt or old study')
    epoch=int(saved['epoch'])+1;updates=cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate_grad_batches'])
    step=epoch*updates
    if (not 1<=epoch<=cfg['epochs'] or saved.get('global_step')!=step or
        saved.get('successful_updates')!=step or saved.get('validated_epoch')!=epoch):
        raise RuntimeError('Only complete finite-update validated epochs may resume/evaluate')
    if len(saved.get('optimizer_states',[]))!=1 or len(saved.get('lr_schedulers',[]))!=1:
        raise RuntimeError('Missing native AdamW/warmup state')
    expected={k:v*warmup_factor(step,cfg) for k,v in peak_rates(cfg).items()}
    rates={g['name']:g['lr'] for g in saved['optimizer_states'][0]['param_groups']}
    if (rates.keys()!=expected.keys() or any(not math.isclose(rates[k],v,rel_tol=1e-9,abs_tol=1e-14)
            for k,v in expected.items()) or saved['lr_schedulers'][0]['last_epoch']!=step):
        raise RuntimeError('Saved learning rates or update-based warmup state changed')
    return saved,epoch
