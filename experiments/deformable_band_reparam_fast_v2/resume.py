"""Explicit native/V1-to-V2 execution migration; full optimizer continuation."""
import argparse
import json
import time
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
import torch

from experiments.coherent_band_recovery.training import identity
from experiments.cross_band_kernel.run import verify_recipe
from experiments.deformable_band_reparam import train as native
from experiments.deformable_band_reparam.run import ROOT, directories
from experiments.deformable_band_reparam_fast.resume import inspect_checkpoint
from experiments.deformable_band_reparam_fast.runtime import install
from train_experiment import CompactCheckpointResume, make_latest_checkpoint
from utils.evaluation_progress import atomic_json
from .protocol import configure_formal_runtime, numerical_flags, validate_previous, validate_selection


class FastExperimentV2(native.StudyExperiment):
    def __init__(self, cfg, descriptor, total_epochs, start_epoch, expected_flags):
        super().__init__(cfg)
        self.fast_descriptor = descriptor
        self.runtime_total_epochs = total_epochs
        self.runtime_start_epoch = start_epoch
        self.expected_flags = expected_flags
        self.previous_runtime = None
        if descriptor['settings'] is not None:
            install(self.net, descriptor['settings'])

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        self.previous_runtime = validate_previous(checkpoint, self.runtime_total_epochs)
        if self.previous_runtime is not None and self.previous_runtime['runtime'].get('version') == 2:
            if self.previous_runtime['runtime'] != self.fast_descriptor:
                raise RuntimeError('V2 runtime already pinned; refusing silent settings change')

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        record = dict(runtime=self.fast_descriptor, total_epochs=self.runtime_total_epochs)
        checkpoint['deformable_band_reparam_fast_v2'] = record
        # An old V1 launcher must reject this checkpoint, not silently downgrade.
        checkpoint['deformable_band_reparam_fast'] = record

    def on_fit_start(self):
        if numerical_flags() != self.expected_flags:
            raise RuntimeError('Formal flags differ from measured benchmark flags')
        atomic_json(self.results / 'fast_runtime_v2_load.json', dict(runtime=self.fast_descriptor,
            total_epochs=self.runtime_total_epochs, starting_completed_epoch=self.runtime_start_epoch,
            original_recipe_sha256=identity(self.cfg), numerical_flags=numerical_flags(),
            previous_runtime=self.previous_runtime))
        print('V2 RUNTIME ONLY: full AdamW/epoch-sampler resume; SAME batch, updates, constant LR, L1 and model.', flush=True)

    def on_train_start(self):
        super().on_train_start()
        if int(self.global_step) != self.runtime_start_epoch * self.cfg['updates_per_epoch']:
            raise RuntimeError('Optimizer/global-step restoration failed')
        actual = {g['name']: g['lr'] for g in self.trainer.optimizers[0].param_groups}
        expected = dict(backbone=self.cfg['backbone_lr'], retained_adapters=self.cfg['retained_lr'],
            new_sampling=self.cfg['new_lr'])
        if actual != expected or numerical_flags() != self.expected_flags:
            raise RuntimeError('Restored LR or numerical flags changed')
        path = self.results / 'fast_resume_v2_transitions.json'
        rows = json.loads(path.read_text()) if path.exists() else []
        rows.append(dict(starting_completed_epoch=self.runtime_start_epoch,
            next_phase_epoch=self.runtime_start_epoch + 1, global_step=int(self.global_step),
            total_epochs=self.runtime_total_epochs, runtime=self.fast_descriptor,
            previous_runtime=self.previous_runtime, numerical_flags=numerical_flags()))
        atomic_json(path, rows)
        print(f'VERIFIED V2: next epoch{self.current_epoch + 1}, global_step={self.global_step}; optimizer and sampler restored.', flush=True)

    def on_train_epoch_start(self):
        self.epoch_started = time.monotonic()
        for i in (1, 2, 3):
            getattr(self.net, f'fre{i}').frequency_refine.collect_diagnostics = False
        print(f'V2 RESUME epoch{self.current_epoch + 1}/{self.runtime_total_epochs}; '
            f"updates/epoch={self.cfg['updates_per_epoch']}; "
            f"LRs={[(g['name'], g['lr']) for g in self.trainer.optimizers[0].param_groups]}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--total-epochs', type=int, required=True)
    args = p.parse_args()
    configure_formal_runtime()
    cfg = json.loads(args.config.read_text())
    verify_recipe(cfg)
    record = json.loads(args.selection.read_text())
    validate_selection(cfg, record)
    results, weights = directories(cfg)
    last = weights / 'last.ckpt'
    payload = torch.load(last, map_location='cpu', weights_only=False, mmap=True)
    start = inspect_checkpoint(cfg, payload)
    validate_previous(payload, args.total_epochs)
    if args.total_epochs <= start:
        raise RuntimeError('No remaining epochs')
    del payload
    pl.seed_everything(cfg['seed'], workers=True)
    module = FastExperimentV2(cfg, record['runtime'], args.total_epochs, start, record['flags'])
    best = ModelCheckpoint(dirpath=weights,
        filename='best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}', monitor='val_macro_delta_psnr',
        mode='max', save_top_k=1, auto_insert_metric_name=False, save_on_train_epoch_end=False)
    callbacks = [CompactCheckpointResume(best), native.EpochSampler(), best,
        make_latest_checkpoint(weights), TQDMProgressBar(refresh_rate=10)]
    trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=args.total_epochs,
        precision=cfg['precision'], accumulate_grad_batches=cfg['accumulate'],
        logger=CSVLogger(str(ROOT / 'experiment_logs'), name=cfg['tag'] + '-' + cfg['arm'], version=0),
        callbacks=callbacks, num_sanity_val_steps=0, deterministic='warn', benchmark=False,
        check_val_every_n_epoch=1, log_every_n_steps=25, enable_model_summary=False, default_root_dir=results)
    trainer.fit(module, datamodule=native.StudyData(cfg, start), ckpt_path=str(last), weights_only=False)
    if not trainer.interrupted and trainer.current_epoch >= args.total_epochs:
        atomic_json(results / 'complete.json', dict(status='complete', epochs=args.total_epochs,
            original_recipe_epochs=cfg['epochs'], recipe_sha256=identity(cfg), fast_runtime=record['runtime'],
            best=best.best_model_path, last=str(last), global_step=int(trainer.global_step)))


if __name__ == '__main__':
    main()
