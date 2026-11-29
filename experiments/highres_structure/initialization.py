from pathlib import Path
import torch

from experiments.cross_scale_encoder.runtime import ROOT, VARIANTS, source_digest
from utils.evaluation_progress import file_digest


def resolve_initialization(path=None,choice='best'):
    directory=ROOT/'experiment_checkpoints/cross-scale-encoder-v1-cross-40-seed20261013'
    if path is None:
        paths=list(directory.glob('best-balanced-*.ckpt')) if choice=='best' else [directory/'last.ckpt']
        if len(paths)!=1 or not paths[0].is_file():
            raise RuntimeError('Expected one complete trained cross carrier; pass --init-ckpt explicitly')
        path=paths[0]
    path=Path(path).resolve()
    cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    hp=cp.get('hyper_parameters',{});cfg=hp.get('study_configuration',{})
    if (hp.get('cross_scale_encoder_version')!=1 or hp.get('model_variant')!=VARIANTS['cross']
            or cfg.get('arm')!='cross' or cfg.get('source_sha256')!=source_digest()):
        raise RuntimeError('Initialization must be a trained native-grid cross checkpoint with matching source')
    epoch=cp['epoch']+1;steps=epoch*384
    if (cp.get('global_step')!=steps
            or cp.get('context_spatial_optimizer_steps')!=dict(attempted=steps,successful=steps)):
        raise RuntimeError('Carrier must be a complete finite-update epoch')
    return path,dict(sha256=file_digest(path),epoch=epoch,run_name=cfg['run_name'],
                     source_sha256=cfg['source_sha256'],training_data_sha256=cfg['training_data_sha256'])
