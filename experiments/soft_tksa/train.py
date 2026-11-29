"""L1 only; decoder+latent+frequency joint training; constant peaks from step 0.

The training budget defaults to 20 NEW epochs. Common AdamW moments are
transferred by validated parameter names; new cutoffs start with fresh moments.
Native resume then restores the complete new optimizer/scheduler as usual.
"""

import argparse
import copy
import json
from pathlib import Path

import torch

from experiments.sparse_attention.train import SparseAttentionExperiment, resume_epoch
from experiments.official_msfn.data import EpochDataset
from utils.cart_backbone_scope import is_cart_main_backbone_parameter
from utils.evaluation_progress import atomic_json, file_digest
from experiments.training_reports import TASKS, anomalies, render, window_report
from .runtime import VARIANTS, register, source_digest, training_data_digest


def transfer_moments(model, optimizer, checkpoint):
    """Validate old group layout against the exact old TKSA named parameter order."""
    if checkpoint['hyper_parameters']['model_variant'] != 'cart_ablation_sparse_attention_tksa':
        raise RuntimeError('Optimizer donor must be the trained original-band TKSA')
    groups = {name: [] for name in ('frequency_shared','new_modules','main_backbone')}
    parameters = dict(model.named_parameters())
    for name, parameter in parameters.items():
        if not parameter.requires_grad or '.band_cutoff.' in name:
            continue
        group = ('new_modules' if name.endswith('.attn.mixture_logits') else
                 'main_backbone' if is_cart_main_backbone_parameter(name) else 'frequency_shared')
        groups[group].append(name)
    old = checkpoint['optimizer_states'][0]
    if [g['name'] for g in old['param_groups']] != list(groups):
        raise RuntimeError('Source optimizer groups changed')
    transferred = 0
    for old_group, new_group in zip(old['param_groups'], optimizer.param_groups):
        names = groups[old_group['name']]
        if len(names) != len(old_group['params']) or old_group['name'] != new_group['name']:
            raise RuntimeError('Source optimizer parameter ordering/count changed')
        for name, index in zip(names, old_group['params']):
            parameter = parameters[name]
            # Name/shape checks bind the inferred layout to the donor's model.
            value = checkpoint['state_dict']['net.'+name]
            if value.shape != parameter.shape or not torch.equal(value.cpu(),parameter.detach().cpu()):
                raise RuntimeError(f'Parameter differs from optimizer donor: {name}')
            if index in old['state']:
                state = old['state'][index]
                for key in ('exp_avg','exp_avg_sq'):
                    if state[key].shape != parameter.shape or not torch.isfinite(state[key]).all():
                        raise RuntimeError(f'Invalid AdamW moment: {name}/{key}')
                optimizer.state[parameter] = {k:(v.clone().to(parameter.device) if k != 'step'
                    else v.clone().cpu()) if isinstance(v,torch.Tensor) else copy.deepcopy(v)
                    for k,v in state.items()}
                transferred += 1
        for key,value in old_group.items():
            if key not in {'params','lr','initial_lr','name'}:
                new_group[key] = copy.deepcopy(value)
    return transferred


class SoftTKSAExperiment(SparseAttentionExperiment):
    def __init__(self, *args, joint_configuration, transfer_optimizer=False, **kwargs):
        cfg=joint_configuration
        super().__init__(*args, updates_per_epoch=384, warmup_updates=0,
            lr_start_factor=1.,lr_min_factor=1.,sparse_warmup_updates=0,
            study_fingerprint=cfg['study_fingerprint'],source_sha256=cfg['source_sha256'],
            training_data_sha256=cfg['training_data_sha256'],official_sha256=cfg['official_sha256'],
            training_precision='bf16-mixed',**kwargs)
        self.save_hyperparameters(dict(joint_configuration=cfg,lr_schedule='constant_peak_from_step_zero',
            frequency_definition=('learnable_normalized_soft_ellipse_abs_ifft' if self.net.soft_arm=='soft'
                                  else 'original_integer_mask_fp32_fft')))
        self._transfer_optimizer=transfer_optimizer

    def configure_optimizers(self):
        result=super().configure_optimizers()
        # Parent LambdaLR has start=min=1 and warmup=0: exactly constant peak.
        if self._transfer_optimizer:
            source=self.hparams.joint_configuration['source_checkpoint']
            payload=torch.load(source,map_location='cpu',weights_only=False,mmap=True)
            count=transfer_moments(self.net,result['optimizer'],payload)
            print(f'Preserved AdamW moments for {count} common parameters; new cutoff states start fresh.')
        return result

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self.trainer.train_dataloader.sampler.set_epoch(
            self.hparams.joint_configuration['source_epoch']+self.current_epoch)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('joint_configuration')!=self.hparams.joint_configuration:
            raise RuntimeError('Soft-TKSA configuration changed')
        if checkpoint['hyper_parameters'].get('lr_schedule')!='constant_peak_from_step_zero':
            raise RuntimeError('Not a constant-peak checkpoint')

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        stats=self._validation_stats
        values={name:(stats[i]['psnr']-stats[i]['base_psnr'])/stats[i]['count']
                for i,name in enumerate(('denoise_15','denoise_25','denoise_50','derain','dehaze','deblur','enhance'))}
        values['denoise']=sum(values[k] for k in ('denoise_15','denoise_25','denoise_50'))/3
        output=Path(self.hparams.joint_configuration['report_directory'])
        if self.trainer.sanity_checking:
            # Full fixed validation BEFORE the first update. Preserve it on resume.
            path=output/'initial_validation.json'
            if not path.exists():
                donor=self.hparams.joint_configuration.get('donor_validation_deltas')
                difference={k:values[k]-donor[k] for k in values if k in donor} if donor else None
                atomic_json(path,dict(stage='before_first_update',deltas=values,
                    donor_validation_deltas=donor,initial_minus_donor=difference,
                    note='Same validation protocol; compare with donor epoch, not only official weights.'))
                print('初始化验证（尚未更新；相对官方）:',json.dumps(values,ensure_ascii=False),flush=True)
                if difference:print('初始化相对迁移前权重的变化:',json.dumps(difference,ensure_ascii=False),flush=True)
            return
        epoch=self.current_epoch+1
        atomic_json(output/f'validation-{epoch:03d}.json',dict(epoch=epoch,deltas=values))
        history={}
        for path in sorted(output.glob('validation-*.json')):
            record=json.loads(path.read_text()); history[record['epoch']]=record['deltas']
        events=[e for e in anomalies(history,[]) if e['end_epoch']==epoch]
        if epoch%5==0:
            event=window_report(history,epoch,start=1)
            if event:
                event['note']='本实验各轮均为恒定峰值学习率，无预热；验证ΔPSNR相对官方，阈值仅为提示。'
                events.append(event)
        for event in events:
            atomic_json(output/(event['key']+'.json'),event)
            message=render(event)
            print(message,flush=True)
            with (output/'reports.log').open('a') as f:f.write(message)


def main():
    import train_experiment as shared
    register()
    torch.set_float32_matmul_precision('high')
    original_parser=shared.build_parser
    def parser():
        result=original_parser()
        for action in result._actions:
            if action.dest=='precision':action.choices=('bf16-mixed',)
        result.add_argument('--joint-config',type=Path,required=True)
        result.set_defaults(initial_sampler_epoch=initial_epoch)
        return result
    initial_epoch=0
    args=parser().parse_args()
    cfg=json.loads(args.joint_config.read_text())
    if (cfg['source_sha256']!=source_digest() or cfg['training_data_sha256']!=training_data_digest()
            or file_digest(cfg['source_checkpoint'])!=cfg['source_checkpoint_sha256']
            or file_digest(args.reference_backbone)!=cfg['official_sha256']):
        raise RuntimeError('Source/data/weights changed')
    if args.model_variant!=VARIANTS[cfg['arm']]:raise RuntimeError('Wrong arm')
    expected=dict(epochs=cfg['epochs'],lr=cfg['lr'],cart_backbone_lr=cfg['backbone_lr'],
        new_module_lr=cfg['new_module_lr'],batch_size=2,accumulate_grad_batches=4,
        samples_per_epoch=3072,patch_size=192,seed=20261013,sampling_strategy='original_profile',
        precision='bf16-mixed',warmup_epochs=0,cart_backbone_scope='decoder_latent',
        cart_train_scope='frequency',cart_task_weight=0.,cart_balance_weight=0.,
        validation_fraction=.1,validation_batch_size=1,validation_regression_penalty=2.,checkpoint_policy='compact')
    for key,value in expected.items():
        if getattr(args,key)!=value:raise RuntimeError(f'CLI differs from pinned configuration: {key}')
    if args.resume is None and (args.init_backbone is None or args.init_backbone.resolve()!=Path(cfg['source_checkpoint']).resolve()):
        raise RuntimeError('Initialization must use the pinned donor')
    if args.accelerator in {'auto','gpu'} and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('This BF16 recipe requires a BF16-capable CUDA GPU')
    initial_epoch=cfg['source_epoch']+(resume_epoch(args.resume,384) if args.resume else 0)
    class Configured(SoftTKSAExperiment):
        def __init__(self,*a,**kw):
            super().__init__(*a,joint_configuration=cfg,transfer_optimizer=args.resume is None,**kw)
    # A full sanity validation captures the architecture-migration damage, not
    # a trained result. Resumed runs keep the original initialization report.
    original_trainer=shared.pl.Trainer
    class Trainer(original_trainer):
        def __init__(self,*a,**kw):
            kw['num_sanity_val_steps']=-1 if args.resume is None else 0
            super().__init__(*a,**kw)
    bindings=shared.build_parser,shared.AdaIRExperiment,shared.AdaIRTrainDataset
    try:
        shared.build_parser=parser; shared.AdaIRExperiment=Configured; shared.AdaIRTrainDataset=EpochDataset
        shared.pl.Trainer=Trainer
        shared.main()
    finally:
        shared.build_parser,shared.AdaIRExperiment,shared.AdaIRTrainDataset=bindings
        shared.pl.Trainer=original_trainer


if __name__=='__main__':main()
