"""Independent recipes and native checkpoints; do not edit old study packages."""
import hashlib
import json
from pathlib import Path
import torch
from .model import VERSION, ARMS

ROOT=Path(__file__).resolve().parents[2]


def file_digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def code_digest():
    files=[*sorted(Path(__file__).parent.glob('*.py')),ROOT/'net/model_original.py',
           Path(__file__).parent/'official_provenance.json',
           ROOT/'scripts/run_conditional_aflb.sh',ROOT/'scripts/evaluate_conditional_aflb.sh',
           ROOT/'scripts/run_conditional_aflb_be.sh']
    accepted_script=ROOT/'scripts/train_conditional_aflb_accepted.sh'
    if accepted_script.exists():files.append(accepted_script)
    return digest([(str(path.relative_to(ROOT)),hashlib.sha256(path.read_bytes()).hexdigest()) for path in files])


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def atomic_checkpoint(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');torch.save(payload,temp);temp.replace(path)


def configuration(args,arm,inventory_summary,split_digest,draws):
    cfg=dict(version=VERSION,arm=arm,model_variant='conditional_aflb_'+arm,
        code_sha256=code_digest(),train_root=str(args.train_root.resolve()),
        inventory=inventory_summary,split_sha256=split_digest,seed=args.seed,
        epochs=args.epochs,batch_size=args.batch_size,accumulate=args.accumulate,
        draws_per_epoch=draws,patch_size=args.patch_size,num_workers=args.num_workers,
        noise_sigmas=args.noise_sigmas,validation_fraction=args.validation_fraction,
        max_train_samples=args.max_train_samples,lr=args.lr,min_lr=args.min_lr,
        optimizer=args.optimizer,weight_decay=args.weight_decay,schedule=args.schedule,
        warmup_epochs=args.warmup_epochs,precision=args.precision,
        max_width=args.max_width,window=args.window,row_chunk=args.row_chunk,
        activation_checkpoint=args.activation_checkpoint,clip_grad=args.clip_grad,
        audit_per_task=args.audit_per_task,
        fft_weight=args.fft_weight if arm=='joint_fft' else 0.,fft_reference_size=128,
        initialization='SCRATCH; same original backbone RNG across arms; NO pretrained weights/fitting',
        sampling='All supplied train files; original repeat factors; full shuffled virtual epoch without replacement',
        architecture='Original AdaIR backbone; nonbaseline arms COMPLETELY replace fre1/fre2/fre3',
        baseline_code_note='Current original MGB uses int((h//128)*sigmoid); at patch128 all three low masks are empty. NOT silently corrected; fixed-mask control still required for attribution.',
        validation='Optional scene-held-out TRAIN images, fixed CENTER CROPS; NOT full-image test PSNR',
        selection='Equal-five family mean crop PSNR; noise levels averaged within denoise; last-only if no holdout',
        limitation='Experimental hypothesis; not a paper-ready novelty/performance claim or bit-exact official recipe')
    cfg['fingerprint']=digest(cfg)
    if arm=='mask_control':
        cfg['architecture']='Original AdaIR/AFLBs; ONLY floor each low-mask half-size at one bin, no soft bands/new attention'
        cfg['fingerprint']=digest({k:v for k,v in cfg.items() if k!='fingerprint'})
    if args.init_backbone is not None:
        cfg.update(source_checkpoint=str(args.init_backbone.resolve()),source_sha256=file_digest(args.init_backbone),
            backbone_lr=args.backbone_lr or args.lr,new_module_lr=args.new_module_lr or args.lr,
            fit_steps=args.fit_steps,fit_every=args.fit_every,fit_lr=args.fit_lr,fit_tolerance=args.fit_tolerance,
            fit_feature_weight=args.fit_feature_weight,
            initialization='TRANSFER V2: copy original para1/para2 interface; shared B-style fit on STUDENT rollout with teacher RGB and stage targets; identical B/E initial function; fresh restoration optimizer')
        cfg['fingerprint']=digest({k:v for k,v in cfg.items() if k!='fingerprint'})
    if args.max_train_samples:
        cfg['sampling']='Capped random subset of shuffled original-repeat virtual list each epoch; NOT guaranteed per-image epoch coverage'
        cfg['fingerprint']=digest({k:v for k,v in cfg.items() if k!='fingerprint'})
    if args.accepted_preparation is not None:
        from .accept_preparation import artifact_identity,read_artifact,verify_recipe
        cfg['accepted_preparation']=artifact_identity(args.accepted_preparation)
        cfg['initialization']='TRANSFER V2: explicitly accepted saved shared fitting candidate with residual regression; NO refitting; original failed gate remains recorded; fresh restoration optimizer'
        cfg['fingerprint']=digest({k:v for k,v in cfg.items() if k!='fingerprint'})
        verify_recipe(cfg,read_artifact(args.accepted_preparation,cfg['accepted_preparation']['sha256']))
    return cfg


def check_configuration(cfg):
    if (cfg.get('version')!=VERSION or cfg.get('arm') not in ARMS or
        cfg.get('model_variant')!='conditional_aflb_'+cfg['arm'] or
        cfg.get('fingerprint')!=digest({k:v for k,v in cfg.items() if k!='fingerprint'})):
        raise RuntimeError('Changed conditional-AFLB configuration/version/arm')
    if cfg['code_sha256']!=code_digest():raise RuntimeError('Study code changed; preserve old code or use a fresh tag')


def validate_payload(payload):
    cfg=payload['hyper_parameters']['study_configuration'];check_configuration(cfg)
    if payload['hyper_parameters'].get('model_variant')!=cfg['model_variant']:
        raise RuntimeError('Checkpoint variant mismatch')
    steps=(cfg['draws_per_epoch']+cfg['batch_size']*cfg['accumulate']-1)//(cfg['batch_size']*cfg['accumulate'])
    epoch=payload.get('completed_epochs',0)
    if not 1<=epoch<=cfg['epochs'] or payload.get('successful_updates')!=epoch*steps:
        raise RuntimeError('Only complete finite-update epoch checkpoints may resume/evaluate')
    if (int(payload['state_dict'].get('_conditional_aflb_version',-1))!=VERSION or
        int(payload['state_dict'].get('_conditional_aflb_arm',-1))!=ARMS.index(cfg['arm'])):
        raise RuntimeError('Checkpoint state arm/version mismatch')
    return payload,cfg


def native_checkpoint(path):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    return validate_payload(payload)
