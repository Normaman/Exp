"""Temporary progressive takeover; all selection/evaluation uses PURE new Fre."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.directional_band_recovery.train import StudyExperiment as DirectStudy, score
from experiments.directional_band_recovery.model import AdaIR, optimizer_groups, initialization_record
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.cross_band_kernel.train import StudyData, EpochSampler
from experiments.cross_band_kernel.run import verify_recipe
from experiments.coherent_band_recovery.training import identity, datasets
from experiments.fmr_fre_v2.audit import raw_statistics, assert_safe_raw_statistics
from train_experiment import load_model_weights, make_latest_checkpoint, CompactCheckpointResume
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json, file_digest
from .prepare import prepare, verified_prepared
from .run import ROOT, directories
from .transition import progress, Takeover


def average_tasks(statistics):
    tasks = {}
    for task, row in statistics.items():
        count = row['count']
        values = {k:v/count for k,v in row.items() if k != 'count'}
        tasks[TASK_NAMES[task]] = dict(values, count=count,
            delta_psnr=values['psnr']-values['base_psnr'], delta_ssim=values['ssim']-values['base_ssim'])
    return tasks


class StudyExperiment(DirectStudy):
    def __init__(self, cfg, prepared):
        # Reuse reporting/validation without modifying the pinned direct study.
        pl.LightningModule.__init__(self)
        self.cfg, self.prepared_sha256 = cfg, file_digest(prepared)
        self.save_hyperparameters(dict(cfg=cfg,
            model_variant='cart_ablation_directional_band_recovery_'+cfg['arm'],
            prepared_sha256=self.prepared_sha256, training_only_takeover=True))
        state = load_model_weights(cfg['init_ckpt'])
        torch.manual_seed(cfg['seed'])
        self.net = AdaIR(configuration='directional_band_recovery_'+cfg['arm'], source_state=state)
        payload = torch.load(prepared, map_location='cpu', weights_only=False, mmap=True)
        if payload.get('preparation_signature') != identity(cfg) or not payload.get('preparation_only'):
            raise RuntimeError('Wrong takeover preparation')
        self.net.load_state_dict(load_model_weights(prepared), strict=True)
        groups = optimizer_groups(self.net, cfg['backbone_lr'], cfg['retained_lr'], cfg['new_lr'])
        self.trainability = {g['name']:dict(parameters=sum(p.numel() for p in g['params']), lr=g['lr']) for g in groups}
        self.initialization = dict(initialization_record(self.net), training_only_takeover=True,
            teacher_saved_in_state_dict=False, selection_path='pure_new', same_student_input_targets=True)
        reference = Source().eval().requires_grad_(False)
        reference.load_state_dict(state, strict=True)
        # The reference is intentionally not a registered child: no teacher
        # parameters enter student checkpoints or the optimizer.
        object.__setattr__(self, '_reference', reference)
        self.results, self.checkpoints = directories(cfg)
        self.history_path = self.results/'history.json'
        self.history = json.loads(self.history_path.read_text()) if self.history_path.exists() else []
        self.epoch_started, self._gradient_epoch = time.monotonic(), None

    def training_step(self, batch, batch_idx):
        _, image, target = batch
        setting = progress(self.cfg, int(self.global_step))
        feature = image.new_zeros((), dtype=torch.float32)
        if setting.mix < 1. or setting.feature_weight > 0.:
            self._reference.to(self.device).eval()
            with Takeover(self.net, self._reference, setting.mix,
                          collect_feature=setting.feature_weight > 0.) as transfer:
                prediction = self.net(image)
                if setting.feature_weight > 0.:
                    feature = transfer.feature_loss()
        else:
            prediction = self.net(image)
        with torch.autocast(device_type=image.device.type, enabled=False):
            reconstruction = (prediction.float()-target.float()).abs().mean()
            loss = reconstruction + setting.feature_weight*feature.float()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite takeover reconstruction/feature loss')
        for name, value in dict(train_loss=loss, train_reconstruction_l1=reconstruction,
                transfer_feature_l1=feature, transfer_mix=setting.mix,
                transfer_feature_weight=setting.feature_weight).items():
            self.log(name, value, on_step=True, on_epoch=True, prog_bar=name in ('train_loss','transfer_mix'),
                     batch_size=image.shape[0])
        if batch_idx == 0:
            # Diagnostic only; NOT a bound on all parameters or every update.
            probes = [self.net.fre1.output.weight, self.net.fre3.output.weight]
            ratio = None
            if setting.feature_weight > 0.:
                main_grads = torch.autograd.grad(reconstruction, probes, retain_graph=True, allow_unused=True)
                side_grads = torch.autograd.grad(feature, probes, retain_graph=True, allow_unused=True)
                def norm(values):
                    values = [v.detach().float().square().sum() for v in values if v is not None]
                    return torch.stack(values).sum().sqrt() if values else feature.new_zeros(())
                ratio = float(setting.feature_weight*norm(side_grads)/norm(main_grads).clamp_min(1e-12))
            path = self.results/'transfer_gradient_probe.json'
            rows = json.loads(path.read_text()) if path.exists() else []
            atomic_json(path, [x for x in rows if x['epoch'] < self.current_epoch+1]+[
                dict(epoch=self.current_epoch+1, global_step=int(self.global_step), mix=setting.mix,
                     feature_weight=setting.feature_weight, weighted_aux_to_reconstruction_norm=ratio,
                     scope='fre1/fre3 output weights, first batch only; diagnostic NOT all-layer bound')])
        return loss

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        setting = progress(self.cfg, int(self.global_step))
        print(f'TAKEOVER phase={setting.phase}; mix={setting.mix:.6f}; '
              f'feature_weight={setting.feature_weight:.6f}; validation/best=PURE NEW ONLY', flush=True)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint['takeover_schema'] = 1
        checkpoint['takeover_selection_path'] = 'pure_new'
        checkpoint['takeover_next_update'] = int(self.global_step)

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if (checkpoint.get('takeover_schema') != 1 or
                checkpoint.get('takeover_selection_path') != 'pure_new'):
            raise RuntimeError('Only native pure-selected takeover checkpoints can resume')

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self.mixed_statistics = defaultdict(lambda:dict(count=0, psnr=0., ssim=0., base_psnr=0., base_ssim=0.))
        # Report the last update actually used, not a one-update-ahead schedule.
        self.validation_progress = progress(self.cfg, max(0, int(self.global_step)-1))

    def validation_step(self, batch, batch_idx):
        # The inherited native validation and causal interventions NEVER have
        # takeover hooks. Therefore val_macro_delta_psnr is pure new only.
        if getattr(self.net, '_takeover_active', False):
            raise RuntimeError('Leaked takeover hooks into native validation')
        super().validation_step(batch, batch_idx)
        if self.validation_progress.mix == 1.:
            return  # Mixed == native by construction; no duplicate forward.
        metadata, image, target = batch
        task, content = int(metadata[1][0]), metadata[2][0]
        baseline = self.reference_cache.get(task, content)
        self._reference.to(self.device).eval()
        with torch.autocast(device_type=image.device.type, enabled=False):
            with Takeover(self.net, self._reference, self.validation_progress.mix, collect_feature=False):
                _, psnr, ssim = score(self.net(image.float()), target)
        row = self.mixed_statistics[task]
        for k,v in dict(count=1, psnr=psnr, ssim=ssim,
                        base_psnr=baseline['psnr'], base_ssim=baseline['ssim']).items():
            row[k] += v

    def on_validation_epoch_end(self):
        initial = self.trainer.sanity_checking
        if self.validation_progress.mix == 1.:
            mixed_tasks = average_tasks(self.statistics)
        else:
            mixed_tasks = average_tasks(self.mixed_statistics)
        if set(mixed_tasks) != set(self.cfg['tasks']):
            raise RuntimeError('Incomplete mixed-path validation')
        record = dict(mix=self.validation_progress.mix,
            feature_weight=self.validation_progress.feature_weight,
            phase=self.validation_progress.phase, selection_path='pure_new',
            mixed_macro_delta_psnr=sum(v['delta_psnr'] for v in mixed_tasks.values())/5,
            mixed_tasks=mixed_tasks, mixed_equals_native=self.validation_progress.mix == 1.)
        super().on_validation_epoch_end()
        self.log('mixed_macro_delta_psnr', record['mixed_macro_delta_psnr'], prog_bar=False)
        if initial:
            atomic_json(self.results/'initial_transfer_metrics.json', record)
        else:
            self.history[-1]['takeover'] = record
            atomic_json(self.history_path, self.history)
        print('TAKEOVER VALIDATION '+json.dumps({k:v for k,v in record.items() if k != 'mixed_tasks'}), flush=True)


@torch.inference_mode()
def audit_prepared(cfg, prepared):
    """Native-only audit; no formal optimizer, mixing or teacher scaffolding."""
    net = AdaIR(configuration='directional_band_recovery_'+cfg['arm']).cuda().eval()
    net.load_state_dict(load_model_weights(prepared), strict=True)
    source = Source().cuda().eval().requires_grad_(False)
    source.load_state_dict(load_model_weights(cfg['init_ckpt']), strict=True)
    _, validation = datasets(cfg)
    loader = DataLoader(validation, batch_size=1, num_workers=cfg['num_workers'], pin_memory=True)
    statistics = defaultdict(lambda:dict(count=0, psnr=0., ssim=0., base_psnr=0., base_ssim=0.))
    raw_rows = []
    for metadata,image,target in tqdm(loader, desc='Prepared PURE-new audit; NO formal training'):
        image, target = image.cuda(non_blocking=True).float(), target.cuda(non_blocking=True).float()
        with torch.autocast('cuda', enabled=False):
            raw = net(image)
            _, p, s = score(raw, target)
            _, bp, bs = score(source(image), target)
        raw_rows.append(raw_statistics(raw))
        row = statistics[int(metadata[1][0])]
        for k,v in dict(count=1, psnr=p, ssim=s, base_psnr=bp, base_ssim=bs).items():
            row[k] += v
    tasks = average_tasks(statistics)
    if set(tasks) != set(cfg['tasks']):
        raise RuntimeError('Incomplete preparation audit')
    raw = {k:sum(x[k] for x in raw_rows)/len(raw_rows) for k in ('raw_rms','outside_01_fraction')}
    assert_safe_raw_statistics(raw)
    atomic_json(directories(cfg)[0]/'prepared_rgb_audit.json',
        dict(recipe_sha256=identity(cfg), prepared_sha256=file_digest(prepared), tasks=tasks, raw=raw,
             macro_delta_psnr=sum(v['delta_psnr'] for v in tasks.values())/5,
             kind='PURE new path; before formal updates; fixed holdout NOT public test'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    if args.resume and args.prepare_only:
        raise ValueError('Resume never prepares again')
    cfg = json.loads(args.config.read_text())
    if cfg.get('study') != 'directional_band_takeover' or cfg.get('takeover_schema') != 1:
        raise RuntimeError('Wrong takeover recipe')
    verify_recipe(cfg)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if not torch.cuda.is_available():
        raise RuntimeError('User-launched preparation/training requires idle CUDA')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    pl.seed_everything(cfg['seed'], workers=True)
    results, weights = directories(cfg)
    if not args.resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError('Existing trained weights; refusing overwrite')
    prepared = verified_prepared(cfg) if args.resume else prepare(cfg)
    if args.prepare_only:
        audit_prepared(cfg, prepared)
        print('Preparation/audit only; NO formal training.', flush=True)
        return
    resume, start = None, 0
    if args.resume:
        resume = weights/'last.ckpt'
        saved = torch.load(resume, map_location='cpu', weights_only=False, mmap=True)
        start = int(saved['epoch'])+1
        if (saved.get('directional_band_recipe_sha256') != identity(cfg) or
                saved.get('directional_band_prepared_sha256') != file_digest(prepared) or
                saved.get('takeover_schema') != 1 or
                int(saved['global_step']) != start*cfg['updates_per_epoch']):
            raise RuntimeError('Only same-recipe completed-epoch native resume is supported')
        del saved
    module = StudyExperiment(cfg, prepared)
    best = ModelCheckpoint(dirpath=weights, filename='best-pure-{epoch:03d}-{val_macro_delta_psnr:.4f}',
        monitor='val_macro_delta_psnr', mode='max', save_top_k=1, auto_insert_metric_name=False,
        save_on_train_epoch_end=False)
    callbacks = [EpochSampler(), best, make_latest_checkpoint(weights), TQDMProgressBar(refresh_rate=10)]
    if args.resume:
        callbacks.insert(0, CompactCheckpointResume(best))
    trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=cfg['epochs'], precision=cfg['precision'],
        accumulate_grad_batches=cfg['accumulate'],
        logger=CSVLogger(str(ROOT/'experiment_logs'), name=cfg['tag']+'-'+cfg['arm'], version=0),
        callbacks=callbacks, num_sanity_val_steps=0 if args.resume else -1, deterministic='warn', benchmark=False,
        check_val_every_n_epoch=1, log_every_n_steps=25, enable_model_summary=False, default_root_dir=results)
    trainer.fit(module, datamodule=StudyData(cfg, start), ckpt_path=str(resume) if resume else None,
        weights_only=False if resume else None)
    if not trainer.interrupted and trainer.current_epoch >= cfg['epochs']:
        atomic_json(results/'complete.json', dict(status='complete', epochs=cfg['epochs'],
            recipe_sha256=identity(cfg), best=best.best_model_path, last=str(weights/'last.ckpt'),
            global_step=int(trainer.global_step), selection_path='pure_new'))


if __name__ == '__main__':
    main()
