"""Construct exact architecture/optimizer layouts for verification, not training."""
import copy
import inspect

import torch
from train_experiment import AdaIRExperiment,load_model_weights
from evaluate_experiment import clean_state_dict
from experiments.reference_recovery.runtime import register


def from_checkpoint(payload,kind,device='cpu'):
    register();hp=payload['hyper_parameters'];cfg=hp['study_configuration']
    kwargs={}
    for name,p in inspect.signature(AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        if name in hp:kwargs[name]=copy.deepcopy(hp[name])
        elif p.default is inspect.Parameter.empty:raise RuntimeError(f'Missing checkpoint hyperparameter: {name}')
    kwargs['init_backbone']=None
    model=kind(**kwargs,study_configuration=copy.deepcopy(cfg),
        updates_per_epoch=hp['updates_per_epoch'],warmup_updates=hp['warmup_updates'],
        lr_start_factor=hp['lr_start_factor'],lr_min_factor=hp['lr_min_factor'],
        study_fingerprint=hp['study_fingerprint'],source_sha256=hp['source_sha256'],
        training_data_sha256=hp['training_data_sha256'],official_sha256=hp['official_sha256'],
        training_precision=hp['training_precision'])
    model.net.load_state_dict(clean_state_dict(payload),strict=True)
    model.on_load_checkpoint(payload)
    model=model.to(device).train()
    result=model.configure_optimizers();optimizer=result['optimizer']
    optimizer.load_state_dict(copy.deepcopy(payload['optimizer_states'][0]))
    result['lr_scheduler']['scheduler'].load_state_dict(copy.deepcopy(payload['lr_schedulers'][0]))
    return model,optimizer,result['lr_scheduler']['scheduler']
