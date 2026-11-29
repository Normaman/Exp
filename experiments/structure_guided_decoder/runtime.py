import json
from pathlib import Path
import torch
from evaluate_experiment import clean_state_dict
from experiments.frequency_loss.runtime import DEFAULT_SOURCE
from experiments.frequency_loss.run import inspect_source
from experiments.frequency_loss.runtime import source_digest as parent_digest
from experiments.star_encoder.runtime import training_data_digest
from experiments.star_encoder.data import dataset_args
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest
from .model import ARMS,VERSION,PREFIX

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {arm:'cart_ablation_'+PREFIX+arm for arm in ARMS}


def register():
    from utils.model_factory import MODEL_MODULES
    for variant in VARIANTS.values():
        module = 'experiments.structure_guided_decoder.model'
        if MODEL_MODULES.get(variant) not in (None,module):raise RuntimeError('Model registry collision')
        MODEL_MODULES[variant] = module


def source_digest():
    paths = [*sorted(Path(__file__).parent.glob('*.py')),
             ROOT/'scripts/run_structure_guided_decoder.sh',ROOT/'scripts/evaluate_structure_guided_decoder.sh']
    return protocol_digest(dict(parent=parent_digest(),files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in paths]))


def configuration(args,arm):
    previous,epoch = inspect_source(args.source)
    cfg = dict(version=VERSION,arm=arm,model_variant=VARIANTS[arm],seed=20261013,
        source_checkpoint=str(args.source.resolve()),source_checkpoint_sha256=file_digest(args.source),
        source_epoch=previous['source_epoch']+epoch,source_sha256=source_digest(),
        training_data_sha256=training_data_digest(),official_sha256=previous['official_sha256'],
        official_checkpoint=str((ROOT/'ckpt/adair5d.ckpt').resolve()),
        epochs=args.epochs,lr=args.lr,backbone_lr=args.backbone_lr,new_module_lr=args.new_module_lr,
        precision=args.precision,samples_per_epoch=3072,batch_size=2,accumulate_grad_batches=4,
        patch_size=192,num_workers=args.num_workers,full_validation_every=5,audit_per_task=2,
        structure_weight=args.structure_weight,structure_warmup_updates=384,
        prepare_max_steps=args.prepare_max_steps,prepare_check_every=128,prepare_lr=args.prepare_lr,
        prepare_per_task=4,init_tolerance=args.init_tolerance,
        run_name=f'{args.tag}-{arm}-{args.epochs}-seed20261013',
        report_directory=str(ROOT/'experiment_results/structure_guided_decoder'/args.tag/arm),
        loss='final RGB L1 + ramped matching-state local-contrast-gradient readout supervision (all five tasks)',
        optimizer='fresh AdamW after bounded functional migration; exact native optimizer resume',
        lr_schedule='constant grouped peak; no automatic decay/early stop',
        sampling='five families at equal probability; denoising sigma25 only; deterministic per-draw crops/noise',
        selection='equal-five-task mean PSNR on fixed training-side full images; never test images',
        no_baseline_training=True)
    cfg['study_fingerprint'] = protocol_digest(cfg)
    return cfg


def validate_configuration(cfg):
    if cfg.get('version') != VERSION or cfg.get('arm') not in ARMS:raise RuntimeError('Wrong structure study/version')
    if cfg.get('study_fingerprint') != protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'}):
        raise RuntimeError('Configuration signature changed')
    if cfg['source_sha256'] != source_digest():raise RuntimeError('Study source changed; use a new tag')
    if cfg['training_data_sha256'] != training_data_digest():raise RuntimeError('Reduced training data changed')
    for key,digest in [('source_checkpoint','source_checkpoint_sha256'),('official_checkpoint','official_sha256')]:
        if file_digest(cfg[key]) != cfg[digest]:raise RuntimeError('Reference weights changed: '+key)


def data_args(cfg,split,initial_epoch=None):
    args = dataset_args(cfg,split,patch=cfg['patch_size'])
    args.samples_per_epoch = cfg['samples_per_epoch']
    args.initial_sampler_epoch = cfg['source_epoch']+(initial_epoch or 0)
    return args


def load_payload(path):
    return torch.load(path,map_location='cpu',weights_only=False,mmap=True)


def cpu_state(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def native_checkpoint(path,cfg):
    saved = load_payload(path)
    hp = saved.get('hyper_parameters',{})
    if hp.get('structure_decoder_version') != VERSION or hp.get('study_configuration') != cfg:
        raise RuntimeError('Native checkpoint belongs to a different study')
    epoch = int(saved['epoch'])+1
    updates = cfg['samples_per_epoch']//(cfg['batch_size']*cfg['accumulate_grad_batches'])
    if saved['global_step'] != epoch*updates or saved.get('successful_updates') != saved['global_step']:
        raise RuntimeError('Only complete finite-update epochs may resume')
    return saved,epoch


def prepared_paths(cfg):
    folder = Path(cfg['report_directory'])/'preparation'
    return folder,folder/'prepared.ckpt',folder/'report.json',folder/'fit-last.pt'


def check_prepared(cfg):
    _,weights,report,_ = prepared_paths(cfg)
    if not weights.exists() or not report.exists():return False
    data = json.loads(report.read_text())
    if data.get('study_fingerprint') != cfg['study_fingerprint']:raise RuntimeError('Migration study changed')
    if not data.get('passed'):return False
    if data.get('prepared_sha256') != file_digest(weights):raise RuntimeError('Prepared weights changed')
    return True
