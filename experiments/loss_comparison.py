"""Offline four-arm matched loss comparison;15 NEW epochs per arm by default.

Isolated adapter over the signed existing five-task frequency-loss study.
No previous training code, configurations, calibrations or weights are edited.
"""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import statistics
import sys
import torch

from experiments import frequency_loss_all as uniform
from experiments.frequency_loss import run as queue,calibrate as calibration,train,evaluate
from experiments.frequency_loss.runtime import ROOT
from experiments.loss_comparison_losses import (ARMS,STRUCTURE_DESCRIPTION,
    restoration_loss,output_gradient_statistics)
from utils.evaluation_progress import atomic_json,file_digest,protocol_digest

MODULE='experiments.loss_comparison'
ORIGINAL_RECIPE=uniform.recipe
ORIGINAL_LOAD=calibration.load_calibration


def source_digest():
    files=[Path(__file__),ROOT/'experiments/loss_comparison_losses.py',
           ROOT/'scripts/run_loss_comparison.sh',ROOT/'scripts/evaluate_loss_comparison.sh']
    return protocol_digest(dict(parent=uniform.source_digest(),
        files=[(str(p.relative_to(ROOT)),file_digest(p)) for p in files]))


def recipe(cfg):
    result=ORIGINAL_RECIPE(cfg)
    result.update(version=3,loss_comparison_version=1,auxiliary_arms=list(ARMS[1:]),
        structure=STRUCTURE_DESCRIPTION)
    return result


def load_calibration(cfg):
    data=ORIGINAL_LOAD(cfg)
    for arm in ARMS[1:]:
        value=data['weights'].get(arm)
        if value is None or not math.isfinite(value) or value<=0:
            raise RuntimeError('Missing/invalid comparison coefficient: '+arm)
    return data


def calibrate(cfg,device='cpu'):
    path=Path(cfg['calibration_path'])
    if path.exists():return load_calibration(cfg)
    if cfg['frequency_loss_scope']!='all' or file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']:
        raise RuntimeError('Need unchanged source and all-task supervision')
    device=torch.device(device);torch.manual_seed(cfg['seed'])
    net=calibration.AdaIR(configuration='star_encoder_transfer_l2_joint').to(device).eval().requires_grad_(False)
    net.load_state_dict(calibration.clean_state_dict(torch.load(cfg['source_checkpoint'],map_location='cpu',weights_only=False,mmap=True)))
    dataset=calibration.FiveTaskDataset(calibration.dataset_args(cfg,'train'))
    if not dataset.is_training:raise RuntimeError('Calibration must use TRAINING split only')
    dataset.sampler.set_epoch(cfg['source_epoch'])
    counts={task:0 for task in uniform.TASKS};records=[]
    previous=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest')
    try:
        for key in dataset.sampler:
            task=int(dataset.sample_ids[key[0]]['de_type'])
            if task not in counts or counts[task]>=cfg['calibration_per_task']:continue
            metadata,image,target=dataset[key]
            image,target=image[None].to(device),target[None].to(device)
            with torch.no_grad(),torch.autocast(device_type=device.type,enabled=False):prediction=net(image.float())
            records.append(dict(task=task,image=str(metadata[0]),draw=list(key),
                                **output_gradient_statistics(prediction,target)))
            counts[task]+=1
            print(f'Loss calibration {len(records)}/{5*cfg["calibration_per_task"]}, task{task}; '
                  'training-only output gradients, no model update',flush=True)
            if all(n==cfg['calibration_per_task'] for n in counts.values()):break
    finally:
        torch.set_float32_matmul_precision(previous)
    if any(n!=cfg['calibration_per_task'] for n in counts.values()):
        raise RuntimeError('Insufficient training crops for calibration')
    weights,ratios,by_task={},{},{}
    for arm in ARMS[1:]:
        median=statistics.median(r[arm]['gradient_ratio'] for r in records)
        if not math.isfinite(median) or median<=1e-12:raise RuntimeError('Degenerate auxiliary gradient')
        weights[arm]=min(cfg['frequency_gradient_ratio']/median,cfg['maximum_frequency_weight'])
        ratios[arm]=weights[arm]*median
        by_task[arm]={str(task):weights[arm]*statistics.median(r[arm]['gradient_ratio']
            for r in records if r['task']==task) for task in uniform.TASKS}
    data=dict(recipe=recipe(cfg),fingerprint=protocol_digest(recipe(cfg)),records=records,weights=weights,
        achieved_median_output_gradient_ratio=ratios,per_task_output_gradient_ratio=by_task,
        note='One fixed coefficient per auxiliary arm shared across all five tasks. '
             'Same training crops and median output-gradient target; not equal parameter gradients. '
             'GT/input of Rain100L24/74 and other test/validation images are NOT calibration samples.')
    data['integrity']=protocol_digest(data);atomic_json(path,data)
    print('Fixed matched coefficients: '+json.dumps(weights),flush=True)
    return data


class LossComparisonExperiment(train.FrequencyLossExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.save_hyperparameters(dict(loss_comparison_version=1,
            auxiliary_definition='none' if self.hparams.study_configuration['arm']=='l1'
            else self.hparams.study_configuration['loss']))

    def training_step(self,batch,batch_idx):
        metadata,image,target=batch
        prediction=self.net(image);cfg=self.hparams.study_configuration
        ramp=min((self.global_step+1)/max(cfg['frequency_warmup_updates'],1),1.)
        loss,parts=restoration_loss(prediction,target,metadata[1],cfg['arm'],self.frequency_coefficient,ramp)
        for name,value in parts.items():
            self.log('loss_'+name,value,on_step=True,on_epoch=True,batch_size=len(image))
        if cfg['arm']!='l1' and batch_idx%200==0:
            pixel=torch.autograd.grad(parts['pixel'],prediction,retain_graph=True)[0].float()
            auxiliary=torch.autograd.grad(parts['weighted_auxiliary'],prediction,retain_graph=True)[0].float()
            self.log('auxiliary_output_gradient_ratio',auxiliary.norm()/pixel.norm().clamp_min(1e-12),on_step=True,on_epoch=False)
            self.log('auxiliary_output_gradient_cosine',(pixel*auxiliary).sum()/(pixel.norm()*auxiliary.norm()).clamp_min(1e-12),on_step=True,on_epoch=False)
        self.log('auxiliary_ramp',ramp,on_step=True,on_epoch=False)
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(image))
        return loss

    def on_train_epoch_start(self):
        self._configure_cart_trainability();self.selection_ready=False
        cfg=self.hparams.study_configuration
        self.trainer.train_dataloader.sampler.set_epoch(cfg['source_epoch']+self.current_epoch)
        print(f'Loss comparison {cfg["arm"]}, epoch{self.current_epoch+1}/{cfg["epochs"]}; '
              f'fixed lambda={self.frequency_coefficient:.6g}; all five tasks, '
              'all active backbone trainable; constant grouped LR.',flush=True)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('loss_comparison_version')!=1:
            raise RuntimeError('Wrong four-arm comparison checkpoint version')


@contextmanager
def comparison_entrypoints():
    # All rebinding is temporary and process-local. Subprocesses enter this
    # same adapter; old experiments retain their original on-disk identity.
    with uniform.uniform_entrypoints():
        changes=[]
        def bind(module,name,value):
            changes.append((module,name,getattr(module,name)));setattr(module,name,value)
        old_parser,old_configurations,old_command=queue.parser,queue.configurations,queue.command
        def parser():
            p=old_parser();p.set_defaults(tag='loss-comparison-v1',epochs=15,arms=list(ARMS))
            p.description=__doc__;return p
        def configurations(args):
            jobs=old_configurations(args)
            for cfg in jobs:
                cfg.update(loss_comparison_version=1,structure_definition=STRUCTURE_DESCRIPTION,
                    auxiliary_arms=list(ARMS[1:]),
                    controls=f'same source/data order/augmentation/{args.epochs} NEW epochs/all-scope constant LR/validation; only loss differs',
                    supervision='same L1 plus selected auxiliary formula/coefficient for ALL five tasks; no task-conditioned loss mask',
                    loss=('final_L1_only' if cfg['arm']=='l1' else 'final_L1_plus_multiscale_signed_gradient'
                          if cfg['arm']=='structure' else 'final_L1_plus_'+cfg['arm']))
                cfg.pop('study_fingerprint');cfg['study_fingerprint']=protocol_digest(cfg)
            return jobs
        def command(*args,**kwargs):
            argv=old_command(*args,**kwargs);argv[3]=MODULE;return argv
        try:
            variants={arm:'cart_ablation_star_encoder_transfer_l2_joint' for arm in ARMS}
            for module,name,value in ((queue,'ARMS',ARMS),(queue,'VARIANTS',variants),(train,'VARIANTS',variants),
                (evaluate,'ARMS',ARMS),(queue,'parser',parser),(queue,'configurations',configurations),
                (queue,'command',command),(queue,'source_digest',source_digest),(queue,'calibrate',calibrate),
                (calibration,'recipe',recipe),(calibration,'load_calibration',load_calibration),
                (train,'load_calibration',load_calibration),(train,'source_digest',source_digest),
                (evaluate,'source_digest',source_digest),(train,'FrequencyLossExperiment',LossComparisonExperiment),
                (uniform,'MODULE',MODULE)):
                bind(module,name,value)
            yield
        finally:
            for module,name,value in reversed(changes):setattr(module,name,value)


def main():
    with comparison_entrypoints():
        if '--study-config' in sys.argv:train.main()
        elif '--ckpt' in sys.argv:evaluate.main()
        else:
            args=queue.parser().parse_args()
            if args.phase=='evaluate':uniform.evaluation_queue(args)
            else:queue.main()


if __name__=='__main__':main()
